"""The branch of waves with two crests of different heights that bifurcates at S2, in floating point.

Shifted by pi/6, so that the crests of the Stokes wave lie at the multiples of pi/3, the waves of this branch lie in
E_3 (the cos(3ku)) and the kernel function of S2 in the cosines with k = 3 mod 6.  The script starts from the zero of
the desingularized system at s = 0 of data/sub/s2_00.npz, follows the branch in E_3 by Newton's method for
F(w, lam) = 0 with the amplitude a = ell(w) of its part outside E_6 as the parameter (ell the functional of the
segment, shifted), with a secant predictor, and prints the speed c, the heights w(0) and w(pi/3) of the two crests,
min(lam - 2 w) (the waves are regular while it is positive; the run stops when it is not), and the eigenvalues nearest
zero of |D|^-1 L_w, with the number of negative ones in brackets, on
  - E_3 itself (a zero there is a fold or a bifurcation within the class),
  - the sines with k = 0 mod 3, the odd functions of period 2 pi/3, which contain w' (the two nearest zero are
    printed; a second zero would be a symmetry-breaking bifurcation of the waves with two crests),
  - the cosines with k = 1, 2 mod 3, the functions of period 2 pi outside E_3 (the translation by 2 pi/3 mixes
    them with the sines, so they suffice), where a zero would be a bifurcation into waves of three times the period.
Run: python experiments/s2_branch.py N amax da"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw.cheb import eval_float  # noqa: E402
from nsw.desing import class_indices  # noqa: E402


def shift(x, theta):
    """The coefficients of x(u + theta) in the real layout."""
    N = nm.nmodes(x)
    k = np.arange(1, N + 1)
    a, b = x[1:N + 1], x[N + 1:]
    co, si = np.cos(k * theta), np.sin(k * theta)
    out = x.copy()
    out[1:N + 1] = a * co + b * si
    out[N + 1:] = b * co - a * si
    return out


def nearest(J, idx, k, n=1):
    """The n eigenvalues of |D|^-1 L_w on the span of idx nearest zero, and the number of eigenvalues below -1e-12
    (they are real, since L_w is symmetric; a single crossing of zero between two steps changes the number)."""
    ev = np.linalg.eigvals(J[np.ix_(idx, idx)] / k[idx][:, None]).real
    return ev[np.argsort(np.abs(ev))[:n]], int((ev < -1e-12).sum())


def main(N, amax, da):
    d = np.load("data/sub/s2_00.npz")
    Z = [eval_float(d[key], -1.0) for key in ("P", "R")]
    lam = float(eval_float(d["LAM"][:, None], -1.0)[0])
    rho = float(d["rho"])
    p, r = [nm.pad(shift(z, np.pi / 6), N) for z in Z]
    ell = nm.pad(shift(d["ell"], np.pi / 6), N)
    E3 = class_indices(N, ("cos", 3, (0,)))
    S3 = class_indices(N, ("sin", 3, (0,)))
    C12 = class_indices(N, ("cos", 3, (1, 2)))
    assert np.abs(r[np.setdiff1d(np.arange(2 * N + 1), class_indices(N, ("cos", 6, (3,))))]).max() < 1e-12
    k = np.maximum(nm.kvec(N), 1.0)

    def newton(w, lam, a):
        for it in range(40):
            J = nm.jacobian(w, lam)
            A = np.zeros((len(E3) + 1, len(E3) + 1))
            A[:-1, :-1] = J[np.ix_(E3, E3)]
            A[:-1, -1] = nm.Dabs(w)[E3]
            A[-1, :-1] = ell[E3]
            rhs = -np.concatenate([nm.F(w, lam)[E3], [ell @ w - a]])
            dz = np.linalg.solve(A, rhs)
            w = w.copy()
            w[E3] += dz[:-1]
            lam += dz[-1]
            if np.abs(dz).max() < 1e-14:
                break
        return w, lam, float(np.abs(rhs).max()), it

    a = rho                     # the point s = 1 of the segment; p + r at s = 0 is the first guess
    w, lam, res, _ = newton(p + r, lam, a)
    prev = None
    step = 0
    while a <= amax + 1e-15:
        J = nm.jacobian(w, lam)
        (e3,), n3 = nearest(J, E3, k)
        s3, ns = nearest(J, S3, k, 2)
        (c12,), nc = nearest(J, C12, k)
        x = np.array([0.0, np.pi / 3])
        crest = [float(w[0] + sum(w[j] * np.cos(j * u) for j in range(1, N + 1))) for u in x]
        tail = np.abs(w[N - 50:N + 1]).max()
        qmin = (lam - 2 * nm.to_grid(w, nm.grid_size(4 * N))).min()
        print(f"a = {a:.5e}: c {np.sqrt(lam):.10f} crests {crest[0]:.6f} {crest[1]:.6f} min(lam-2w) {qmin:.4f} tail "
              f"{tail:.0e} res {res:.0e} | E3 {e3:+.3e} [{n3}] | odd {s3[0]:+.2e} {s3[1]:+.3e} [{ns}]"
              f" | period 2pi {c12:+.3e} [{nc}]", flush=True)
        if qmin <= 0:
            break
        step += 1
        anew = a + (da if a >= da else min(da, 10 * a))
        if prev is None:
            wg, lg = w, lam
        else:
            f = (anew - a) / (a - prev[2])
            wg, lg = w + f * (w - prev[0]), lam + f * (lam - prev[1])
        prev = (w, lam, a)
        w, lam, res, it = newton(wg, lg, anew)
        a = anew
        if res > 1e-10 or not np.isfinite(lam):
            print(f"a = {a:.5e}: Newton failed (residual {res:.1e})", flush=True)
            break


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
