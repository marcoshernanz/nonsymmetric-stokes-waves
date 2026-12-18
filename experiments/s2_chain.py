"""A chain from the period doubling S2, in floating point: the bifurcation point Q on the branch of waves with two
crests (experiments/s2_branch.py) into even waves of period 2 pi, and the branch from Q.

In the frame shifted by pi/6 the waves of the branch from S2 lie in E_3 (cos 3ku).  The script follows that branch
with the parameter a = ell(w) of experiments/s2_branch.py, locates Q, where the eigenvalue nearest zero of
|D|^-1 L_w on the cosines with k = 1, 2 mod 3 vanishes, and takes the eigenvector there as the kernel function r.
It then follows the desingularized system of nsw/segment.py with P = E_3, R = the cosines with k = 1, 2 mod 3
(P + R = E_1), ell(r) = rho = 1e-5, for s in [0, 1] and both signs of s, and continues with the original system on E_1
and the parameter b = ell(w_R).  Along the new branch it prints the speed, the norm of the part of w in R,
min(lam - 2 w) (the waves are regular while it is positive; the run stops at the first printed step where it is
not), the six crest heights, and the two eigenvalues nearest zero of |D|^-1 L_w, with the number of negative ones in
brackets, on E_1 and on the sines (the odd functions; they contain w', so the two nearest zero are printed; a second
zero would be a symmetry-breaking bifurcation).
Run: python experiments/s2_chain.py N bmax db [every] [signs]  (prints every `every`-th step; signs is +-, + or -)"""
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw import segment as sg  # noqa: E402
from nsw.desing import class_indices  # noqa: E402

from nsw.cheb import eval_float  # noqa: E402

sys.path.insert(0, "experiments")
from s2_branch import nearest, shift  # noqa: E402

RHO = 1e-5


def crests(w, N):
    M = nm.grid_size(8 * N)
    g = nm.to_grid(w, M)
    i = np.where((g > np.roll(g, 1)) & (g >= np.roll(g, -1)))[0]
    return np.sort(g[i])[::-1]


def main(N, bmax, db, every=4, signs="+-"):
    d = np.load("data/sub/s2_00.npz")
    p, r = [nm.pad(shift(eval_float(d[key], -1.0), np.pi / 6), N) for key in ("P", "R")]
    lam = float(eval_float(d["LAM"][:, None], -1.0)[0])
    ell3 = nm.pad(shift(d["ell"], np.pi / 6), N)
    C12 = class_indices(N, ("cos", 3, (1, 2)))
    E1 = class_indices(N, ("cos", 1, (0,)))
    SIN = class_indices(N, ("sin", 1, (0,)))
    k = np.maximum(nm.kvec(N), 1.0)
    O3 = sg.System(N, (("cos", 3, (0,)),), (), False, ell3, np.zeros(2 * N + 1))

    # the branch from S2 in E_3 up to Q
    z = O3.pack(p + r, np.zeros(2 * N + 1), lam)
    cache = {}

    def on_branch(a):
        zz, res = O3.newton(cache.get("z", z), 0.0, a, maxit=40)
        cache["z"] = zz
        return zz

    def sig(a):
        w, _, lm, _ = O3.split(on_branch(a))
        return nearest(nm.jacobian(w, lm), C12, k)[0][0]

    grid = np.arange(1e-5, 1.5e-4, 5e-6)
    vals = [sig(a) for a in grid]
    j = next(i for i in range(len(vals) - 1) if vals[i] * vals[i + 1] < 0)
    aQ = brentq(sig, grid[j], grid[j + 1], xtol=1e-14)
    wQ, _, lamQ, _ = O3.split(on_branch(aQ))
    J = nm.jacobian(wQ, lamQ)
    ev, V = np.linalg.eig(J[np.ix_(C12, C12)] / k[C12][:, None])
    i = int(np.argmin(np.abs(ev)))
    v = np.zeros(2 * N + 1)
    v[C12] = V[:, i].real
    print(f"Q on the branch of S2: a = {aQ:.8e}, c = {np.sqrt(lamQ):.10f}, eigenvalue {ev[i].real:+.1e}; crests "
          + " ".join(f"{x:.6f}" for x in crests(wQ, N)[:6]), flush=True)
    clsP, clsR = (("cos", 3, (0,)),), (("cos", 3, (1, 2)),)
    ell = np.zeros(2 * N + 1)
    ell[C12] = v[C12] / (v[C12] @ v[C12])
    rQ = v * RHO / (ell @ v)
    D = sg.System(N, clsP, clsR, False, np.zeros(2 * N + 1), ell)
    O = sg.System(N, clsP + clsR, (), False, ell, np.zeros(2 * N + 1))
    z0, res = D.newton(D.pack(wQ, rQ, lamQ), 0.0, RHO, maxit=40)
    print(f"desingularized zero at s = 0: residual {res:.1e}", flush=True)

    for sign in [1 if x == "+" else -1 for x in signs]:
        zs = z0
        for s in np.linspace(0, sign, 11)[1:]:
            zs, res = D.newton(zs, s, RHO, maxit=40)
        pp, rr, lm, _ = D.split(zs)
        zo = O.pack(pp + sign * rr, np.zeros(2 * N + 1), lm)
        b = sign * RHO
        prev, pb = None, None
        print(f"--- the branch from Q with s {'> 0' if sign > 0 else '< 0'}", flush=True)
        n = 0
        while abs(b) <= bmax + 1e-15:
            zo, res = O.newton(zo, 0.0, b, maxit=40)
            w, _, lm, _ = O.split(zo)
            if res > 1e-10 or not np.isfinite(lm):
                print(f"b = {b:+.4e}: Newton failed (residual {res:.1e})", flush=True)
                break
            if n % every == 0:
                J = nm.jacobian(w, lm)
                e1, n1 = nearest(J, E1, k, 2)
                so, no = nearest(J, SIN, k, 2)
                part = np.abs(w[C12]).sum()
                cr = crests(w, N)
                qmin = (lm - 2 * nm.to_grid(w, nm.grid_size(4 * N))).min()
                print(f"b = {b:+.4e}: c {np.sqrt(lm):.10f} R-part {part:.3e} min(lam-2w) {qmin:+.4f} crests "
                      + " ".join(f"{x:.5f}" for x in cr[:6])
                      + f" | E1 {e1[0]:+.3e} {e1[1]:+.3e} [{n1}] | odd {so[0]:+.1e} {so[1]:+.3e} [{no}]"
                      + f" | res {res:.0e}", flush=True)
                if qmin <= 0:
                    break
            n += 1
            bn = b + sign * db
            zsol = zo
            if prev is not None:
                zo = zsol + (zsol - prev) * (bn - b) / (b - pb)
            prev, pb = zsol, b
            b = bn


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), *[int(x) for x in sys.argv[4:5]], *sys.argv[5:6])
