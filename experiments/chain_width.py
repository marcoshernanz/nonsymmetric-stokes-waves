"""The width of the chain as a function of the depth, in floating point.

The zeros of the desingularized systems at s = 0 of the stages p3, p36 and p6b (nsw/segment.py) are continued from
deep water through h = 12, 10, ..., 1 (as in experiments/bif_depth.py) and then in steps of 0.01 down to hmin, with
the symbol k coth(k h) and a secant predictor in h.  The points P3,6 and P6b lie on branches that leave the Stokes
waves (the class E_6 of the cos(ku) with k = 0 mod 6) at P3; the script measures their distance from the Stokes
waves by the width
    W = sum of |a_k(p)| over k != 0 mod 6
(the part of p outside E_6) and compares it with sigma1, the eigenvalue nearest zero of |D|^-1 L_p at the Stokes wave
p of P3 on the cos(ku) with k = 1, 5 mod 6 (experiments/sigma_depth.py computes the eigenvalue of K_h^-1 L_p
instead, which differs from this one by about 0.2% at h = 0.5; the percentages of the paper are the same with
either).  The desingularized system of P3,6 also
has the zero S6, the Stokes wave at which the linearization has a kernel function in that class; a continuation
that loses the part of p with k = 2, 4 mod 6 has jumped to it, and the script stops that stage.
Run: python experiments/chain_width.py N hmin"""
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


def main(N, hmin):
    nm.kvec = kvec_h
    stages = {}
    for st in ("p3", "p36", "p6b"):
        ell, rho, z = sg.start(st, N)
        D, _ = sg.stage_systems(st, N, ell, rho)
        stages[st] = dict(D=D, rho=rho, z=z, prev=None, hprev=None, alive=True, W0=None)
    E6 = class_indices(N, ("cos", 6, (0,)))
    out6 = np.setdiff1d(np.arange(N + 1), E6)            # the cosines outside E_6
    I24 = class_indices(N, ("cos", 6, (2, 4)))
    I15 = class_indices(N, ("cos", 6, (1, 5)))
    kk = np.maximum(nm.kvec(N), 1.0)
    hs = [np.inf, 12, 10, 8, 7, 6, 5, 4.5, 4, 3.5, 3, 2.75, 2.5, 2.25, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2,
          1.15, 1.1, 1.05, 1.0]
    hs += [round(h, 2) for h in np.arange(0.99, hmin - 1e-9, -0.01)]
    show = {np.inf, 4.0, 2.0, 1.5}
    sig0 = None
    for h in hs:
        cur[0] = h
        line = []
        for st, S in stages.items():
            if not S["alive"]:
                continue
            z0 = S["z"]
            if S["prev"] is not None and np.isfinite(S["hprev"]) and np.isfinite(h) and h < 1.0:
                z0 = S["z"] + (S["z"] - S["prev"]) * (h - S["h"]) / (S["h"] - S["hprev"])
            z, res = S["D"].newton(z0, 0.0, S["rho"], maxit=60)
            S["prev"], S["hprev"] = S["z"], S.get("h", np.inf)
            S["z"], S["h"] = z, h
            p, r, lam, _ = S["D"].split(z)
            if st == "p3":
                J = nm.jacobian(p, lam)
                ev = np.linalg.eigvals(J[np.ix_(I15, I15)] / kk[I15][:, None])
                sig1 = ev[np.argmin(np.abs(ev))].real
                sig0 = sig1 if sig0 is None else sig0
                c3 = np.sqrt(lam)
                line.append(f"c(P3) {c3:.10f} sigma1 {sig1:+.4e} ({sig1 / sig0:.4f})")
                continue
            W = np.abs(p[out6]).sum()
            S["W0"] = W if S["W0"] is None else S["W0"]
            w24 = np.abs(p[I24]).sum()
            if w24 < 1e-12:
                S["alive"] = False
                line.append(f"{st}: lost the modes k = 2, 4 mod 6 (fell onto a Stokes wave), stopped")
                continue
            line.append(f"{st}: c - c(P3) {np.sqrt(lam) - c3:+.4e} W {W:.4e} ({W / S['W0']:.4f}) res {res:.0e}")
        if h in show or (h <= 1.0 and round(100 * h) % 5 == 0):
            print(f"h = {h:5.2f}: " + "; ".join(line), flush=True)
    nm.kvec = deep


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]))
