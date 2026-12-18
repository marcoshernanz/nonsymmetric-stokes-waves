"""The two branches of even waves of period 2 pi that bifurcate at S6, in floating point.

The translation by pi/3, a symmetry of the Stokes wave, acts on the kernel of S6 in the functions with k = +-1 mod 6
(spanned by r = sum c_k cos(ku) and by sum +-c_k sin(ku) for k = +-1 mod 6) as a rotation of order six.  So two
branches of even waves bifurcate: waves that are even about a trough of the Stokes wave (the branch of the
proposition on S6, center "trough") and waves that are even about a crest (center "crest"); neither is a translate
of the other.

The waves of each branch lie in E_1 (all cosines) when the center is put at u = 0.  For the center "trough" the
script starts from the zero of the desingularized system at s = 1 of data/sub/s6_00.npz.  For the center "crest" it
starts from the zero at s = 0, translated by pi/6: the Stokes wave becomes sum (-1)^j a_6j cos(6ju), and the kernel
function that is even about the crest is sum (-1)^m c_k cos(ku) for k = 6m +- 1 (this is sqrt(3) r plus the sine
partner of r, translated by pi/6, divided by two); the functional ell gets the same signs.  The script follows the
branch in E_1 by Newton's method for F(w, lam) = 0 with the amplitude
a = ell(w) of its part outside E_6 as the parameter (ell the functional of the segment), with a secant predictor, and
prints the speed c, the six crest heights, min(lam - 2 w) (the waves are regular while it is positive; the run stops
when it is not), and the two eigenvalues nearest zero of |D|^-1 L_w, with the number of negative ones in brackets,
on
  - E_1 (a zero there is a fold or a bifurcation within the even waves),
  - the sines, the odd functions, which contain w' (a second zero would be a symmetry-breaking bifurcation).
Run: python experiments/s6_branch.py N amax da [every [center]]  (prints every `every`-th step and the last)"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw.cheb import eval_float  # noqa: E402
from nsw.desing import class_indices  # noqa: E402

sys.path.insert(0, "experiments")
from s2_branch import nearest  # noqa: E402
from s2_chain import crests  # noqa: E402


def main(N, amax, da, every=1, center="trough"):
    assert center in ("trough", "crest")
    d = np.load("data/sub/s6_00.npz")
    t0 = 1.0 if center == "trough" else -1.0        # s = 1 or s = 0
    p, r = [nm.pad(eval_float(d[key], t0), N) for key in ("P", "R")]
    lam = float(eval_float(d["LAM"][:, None], t0)[0])
    rho = float(d["rho"])
    ell = nm.pad(d["ell"], N)
    if center == "crest":
        kk = np.arange(N + 1)
        sign = np.where(np.rint(kk / 6).astype(int) % 2 == 0, 1.0, -1.0)
        assert np.abs(p[N + 1:]).max() == 0 and np.abs(r[N + 1:]).max() == 0 and np.abs(ell[N + 1:]).max() == 0
        for x in (p, r, ell):
            x[:N + 1] *= sign                       # for k = 6j the sign is (-1)^j, for k = 6m +- 1 it is (-1)^m
    E1 = class_indices(N, ("cos", 1, (0,)))
    SIN = class_indices(N, ("sin", 1, (0,)))
    k = np.maximum(nm.kvec(N), 1.0)

    def newton(w, lam, a):
        for it in range(40):
            J = nm.jacobian(w, lam)
            A = np.zeros((len(E1) + 1, len(E1) + 1))
            A[:-1, :-1] = J[np.ix_(E1, E1)]
            A[:-1, -1] = nm.Dabs(w)[E1]
            A[-1, :-1] = ell[E1]
            rhs = -np.concatenate([nm.F(w, lam)[E1], [ell @ w - a]])
            dz = np.linalg.solve(A, rhs)
            w = w.copy()
            w[E1] += dz[:-1]
            lam += dz[-1]
            if np.abs(dz).max() < 1e-14:
                break
        return w, lam, float(np.abs(rhs).max())

    a = rho                                         # s = 1
    w, lam, res = newton(p + r, lam, a)
    prev = None
    n = 0
    while a <= amax + 1e-15:
        qmin = (lam - 2 * nm.to_grid(w, nm.grid_size(4 * N))).min()
        if n % every == 0 or qmin <= 0:
            J = nm.jacobian(w, lam)
            e1, n1 = nearest(J, E1, k, 2)
            so, no = nearest(J, SIN, k, 2)
            tail = np.abs(w[N - 50:N + 1]).max()
            print(f"a = {a:.5e}: c {np.sqrt(lam):.10f} min(lam-2w) {qmin:+.4f} crests "
                  + " ".join(f"{x:.5f}" for x in crests(w, N)[:6])
                  + f" tail {tail:.0e} res {res:.0e} | E1 {e1[0]:+.3e} {e1[1]:+.3e} [{n1}]"
                  + f" | odd {so[0]:+.1e} {so[1]:+.3e} [{no}]",
                  flush=True)
        if qmin <= 0:
            break
        n += 1
        anew = a + (da if a >= da else min(da, 10 * a))
        if prev is None:
            wg, lg = w, lam
        else:
            f = (anew - a) / (a - prev[2])
            wg, lg = w + f * (w - prev[0]), lam + f * (lam - prev[1])
        prev = (w, lam, a)
        w, lam, res = newton(wg, lg, anew)
        a = anew
        if res > 1e-10 or not np.isfinite(lam):
            print(f"a = {a:.5e}: Newton failed (residual {res:.1e})", flush=True)
            break


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), *[int(x) for x in sys.argv[4:5]], *sys.argv[5:6])
