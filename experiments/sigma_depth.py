"""The eigenvalue that measures the width of the chain, as a function of the depth, in floating point.

At the Stokes wave p of the point P3 (the zero of the desingularized system of the stage p3 at s = 0, continued from
deep water as in experiments/bif_depth.py, with the symbol k coth(k h)), the script prints the eigenvalue nearest
zero of K_h^-1 L_p (|D|^-1 L_p on deep water; K_h has the symbol k coth(k h)) restricted to the cosines with
k = 1, 5 mod 6 (sigma1, the class of the kernel of P3,6), to the cosines with k = 3 mod 6 (sigma3c) and to the sines
with k = 3 mod 6 (sigma3s), together with the speed c, min(lam - 2p) and the largest of the last 50 Fourier
coefficients of p (the truncation).  The kernel of P3 is in the class k = 2, 4 mod 6; where sigma1 vanishes the
linearization at P3 also has a kernel function of the class of P3,6, so that P3,6 meets P3.  On k = 1, 5 and
k = 2, 4 mod 6 the translation by pi/3, a symmetry of p, mixes cosines and sines, so the cosines suffice there; on
k = 3 mod 6 it multiplies both by -1, and the two classes are different (period doubling of the Stokes waves with
six crests: a kernel function in the sines is even about the points pi/6 + k pi/3).
The continuation goes through h = inf, 12, 10, ..., 1 (as in bif_depth.py) and then in steps of 0.01 down to hmin.
Run: python experiments/sigma_depth.py N hmin"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw import segment as sg  # noqa: E402
from nsw.desing import class_indices  # noqa: E402

deep = nm.kvec
cur = [np.inf]                                     # h


def kvec_h(n):
    k = deep(n)
    h = cur[0]
    if np.isinf(h):
        return k
    out = k.astype(float).copy()
    nz = k > 0
    out[nz] = k[nz] / np.tanh(k[nz] * h)
    return out


def nearest_zero(J, idx, N):
    k = np.maximum(nm.kvec(N), 1.0)[idx]
    ev = np.linalg.eigvals(J[np.ix_(idx, idx)] / k[:, None])
    return ev[np.argmin(np.abs(ev))]


def main(N, hmin):
    nm.kvec = kvec_h
    ell, rho, z = sg.start("p3", N)
    D, _ = sg.stage_systems("p3", N, ell, rho)
    I1 = class_indices(N, ("cos", 6, (1, 5)))
    I3 = class_indices(N, ("cos", 6, (3,)))
    I3s = class_indices(N, ("sin", 6, (3,)))
    hs = [np.inf, 12, 10, 8, 7, 6, 5, 4.5, 4, 3.5, 3, 2.75, 2.5, 2.25, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2,
          1.15, 1.1, 1.05, 1.0]
    hs += [round(h, 2) for h in np.arange(0.99, hmin - 1e-9, -0.01)]
    show = {np.inf, 8, 4, 2, 1.5}
    for h in hs:
        cur[0] = h
        z, res = D.newton(z, 0.0, rho, maxit=60)
        if not (h in show or h <= 1.0 and round(100 * h) % 5 == 0 or h < 0.4):
            continue
        p, r, lam, _ = D.split(z)
        J = nm.jacobian(p, lam)
        s1, s3, s3s = nearest_zero(J, I1, N), nearest_zero(J, I3, N), nearest_zero(J, I3s, N)
        wg = nm.to_grid(p, nm.grid_size(4 * N))
        tail = np.abs(p[N - 50:N + 1]).max()
        print(f"h = {h:6.2f}: res {res:.0e} c {np.sqrt(lam):.10f} min(lam-2p) {(lam - 2 * wg).min():.4f} tail of p "
              f"{tail:.1e} sigma1 {s1.real:+.4e} (imag {abs(s1.imag):.0e}) sigma3c {s3.real:+.4e} sigma3s "
              f"{s3s.real:+.4e}", flush=True)
    nm.kvec = deep


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]))
