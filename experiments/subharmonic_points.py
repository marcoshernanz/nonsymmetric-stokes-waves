"""The bifurcation points of the Stokes waves with six crests near P3 on deep water, in floating point.

Along the branch of Stokes waves p in E_6 (cos(ku), k = 0 mod 6), parametrized by the speed c (Newton for F(p, c^2)
= 0 on E_6 from the wave of P3, data/proof/p3.npz), the script locates the zeros of the eigenvalue nearest zero of
|D|^-1 L_p restricted to
- the cosines with k = 1, 5 mod 6: period sextupling (S6), the class of the kernel of P3,6 on the branch P-3;
- the cosines with k = 2, 4 mod 6: period tripling (P3);
- the sines and the cosines with k = 3 mod 6: period doubling (a kernel function in the sines is even about the
  points pi/6 + j pi/3; the two classes differ because the translation by pi/3 multiplies both by -1)
for c within 6e-4 of c(P3), and prints c and the steepness H/L = (w(pi/6) - w(0)) / (pi/3) of the wave there.
Run: python experiments/subharmonic_points.py N"""
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw import segment as sg  # noqa: E402
from nsw.desing import class_indices  # noqa: E402

CLASSES = [("sextupling, cos k = 1, 5 mod 6", ("cos", 6, (1, 5))),
           ("tripling, cos k = 2, 4 mod 6", ("cos", 6, (2, 4))),
           ("doubling, sin k = 3 mod 6", ("sin", 6, (3,))),
           ("doubling, cos k = 3 mod 6", ("cos", 6, (3,)))]


def main(N):
    ell, rho, z = sg.start("p3", N)
    D, _ = sg.stage_systems("p3", N, ell, rho)
    z, _ = D.newton(z, 0.0, rho)
    p3, _, lam3, _ = D.split(z)
    c3 = np.sqrt(lam3)
    I0 = class_indices(N, ("cos", 6, (0,)))
    k = np.maximum(nm.kvec(N), 1.0)
    H6 = sg.height6(N)

    def stokes(c):
        p, lam = p3.copy(), c * c
        for _ in range(60):
            J = nm.jacobian(p, lam)
            dp = np.linalg.solve(J[np.ix_(I0, I0)], -nm.F(p, lam)[I0])
            p[I0] += dp
            if np.abs(dp).max() < 1e-15:
                break
        return p

    def sigma(c, idx):
        p = stokes(c)
        ev = np.linalg.eigvals(nm.jacobian(p, c * c)[np.ix_(idx, idx)] / k[idx][:, None])
        return ev[np.argmin(np.abs(ev))].real

    print(f"N = {N}: P3 at c = {c3:.10f}", flush=True)
    for name, cl in CLASSES:
        idx = class_indices(N, cl)
        grid = c3 + np.linspace(-6e-4, 6e-4, 25)
        vals = [sigma(c, idx) for c in grid]
        roots = [brentq(lambda c: sigma(c, idx), a, b, xtol=1e-15)
                 for a, b, fa, fb in zip(grid, grid[1:], vals, vals[1:]) if fa * fb < 0]
        for c in roots:
            print(f"{name}: c = {c:.10f}, c - c(P3) = {c - c3:+.4e}, H/L = {(H6 @ stokes(c)) / (np.pi / 3):.6f}",
                  flush=True)
        if not roots:
            print(f"{name}: no zero, the eigenvalue goes from {vals[0]:+.2e} to {vals[-1]:+.2e}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
