"""Conditioning of the desingularized system (nsw/desing.py) along P-6a (floating point).

Prints the norm of the inverse of the Jacobian (from l1 to weighted l1) at t = 0 (P6b) and at points
of the continuation of P-6a, decomposed as w = e + t o with ell(o) = 1.
Usage: python experiments/desingularized.py chain.npz p6a.npz i1 i2 ...
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw.desing import Desing  # noqa: E402


def inv_norm(A, N):
    """||A^{-1}|| from l1 (weights 1) to the weighted l1 norm (weights max(k,1); 1 for lam, beta)."""
    kk = np.maximum(np.arange(0, N + 1), 1)
    w = np.concatenate([kk, kk[1:], [1.0, 1.0]]).astype(float)
    Ainv = np.linalg.inv(A)
    return ((np.abs(Ainv) * w[:, None]).sum(0)).max()


def main(chain, p6a, idx):
    d6 = np.load(chain)
    x6b, lam6b, chi = d6["x6b"], float(d6["lam6b"]), d6["chi6b"]
    N = nm.nmodes(x6b)
    chiS = chi[N + 1:]
    D = Desing(N, chiS / (chiS @ chiS), 1.0)
    dw = nm.deriv(x6b)
    o0 = chi - chi[N + 6] / dw[N + 6] * dw
    o0 = o0 / (D.ell @ o0[N + 1:])
    z0, res = D.newton(D.pack(x6b, o0, lam6b, 0.0), 0.0)
    t0 = time.time()
    print(f"t=0: c={np.sqrt(z0[2 * N + 1]):.10f} res={res:.1e} |DH^-1|={inv_norm(D.DH(z0, 0.0), N):.3e}", flush=True)
    d = np.load(p6a)
    X, lams = d["X"], d["lam"]
    for i in idx:
        x = X[i]
        e = x.copy()
        e[N + 1:] = 0
        o = x - e
        t = D.ell @ o[N + 1:]
        z, res = D.newton(D.pack(e, o / t, lams[i], 0.0), t)
        print(f"i={i} t={t:.4e} c={np.sqrt(z[2 * N + 1]):.10f} beta={z[-1]:.1e} res={res:.1e} "
              f"|DH^-1|={inv_norm(D.DH(z, t), N):.3e} [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]])
