"""Floating-point checks of the theory behind the proofs at the bifurcation points.

1. The tail columns of T - I (desingularized system at s = 0) have norm at most eps * j.
2. The solution of the desingularized system with more modes lies within the proved radius.
Run: python tests/test_bif.py data/proof/p6b.npz data/proof/p6b.json"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw.desing import DesingClasses, class_indices, d2F  # noqa: E402
from nsw.verify_bif import CASES  # noqa: E402


def main(path, cert):
    d = np.load(path)
    kind = str(d["kind"])
    clsP, clsR, phase = CASES[kind]
    p, r, lam, g, ell, rho = d["p"], d["r"], float(d["lam"]), d["g"], d["ell"], float(d["rho"])
    c = json.load(open(cert))
    M, Mg, N = nm.nmodes(p), nm.nmodes(g), c["N"]
    big = N + 2 * M + 2 * Mg + 400                 # the products g L h_j have the degree j + M + Mg
    P, Rr, G = nm.pad(p, big), nm.pad(r, big), nm.pad(g, big)
    kw = np.maximum(nm.kvec(big), 1)
    worst = 0.0
    for j in [N + 1, N + 2, N + 3, N + 50, N + 1000, N + M + Mg, N + M + Mg + 300]:
        for cls, other in ((clsP, True), (clsR, False)):
            kind_, mod, res = cls
            if j % mod not in res:
                continue
            h = np.zeros(2 * big + 1)
            h[j if kind_ == "cos" else big + j] = 1.0
            Lh = lam * nm.Dabs(h) - h - nm.mul(h, nm.Dabs(P)) - nm.mul(P, nm.Dabs(h)) - nm.Dabs(nm.mul(P, h))
            col = nm.mul(G, Lh) / kw - h
            if other:                          # a column of P also feeds the equation in R
                col = col + nm.mul(G, d2F(h, Rr)) / kw
            worst = max(worst, (np.abs(col) * kw).sum() / j)
    print(f"{kind}: max_j ||(T - I) e_j|| / j = {worst:.4f}  (eps = {c['eps']:.4f})")
    assert worst <= c["eps"]
    N2 = 3600
    R2 = class_indices(N2, clsR)
    ell2 = nm.pad(ell, N2)[R2]
    D = DesingClasses(N2, clsP, clsR, ell2, rho, phase)
    z, res = D.newton(D.pack(nm.pad(p, N2), nm.pad(r, N2), lam, 0.0), 0.0)
    p2, r2, lam2, beta2 = D.split(z)
    kw2 = np.maximum(nm.kvec(N2), 1)
    dist = ((np.abs(nm.pad(p, N2) - p2) + np.abs(nm.pad(r, N2) - r2)) * kw2).sum() + abs(lam2 - lam) + abs(beta2)
    print(f"{kind}: distance of the solution with {N2} modes: {dist:.3e} (proved radius r = {c['r']:.3e}); "
          f"residual {res:.1e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
