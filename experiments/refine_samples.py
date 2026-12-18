"""Refine points of the continuation along P-6a to more modes at fixed speed (floating point).

For each index i of the continuation file, solve F(x, lam) + beta w'_6b = 0, b_6(x) = 0 at the
continuation's lam with N modes, starting from the continuation's solution.
Usage: python experiments/refine_samples.py p6a.npz chain.npz N out.npz i1 i2 ...
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br  # noqa: E402


def main(p6a, chain, N, out, idx):
    d = np.load(p6a)
    X, lams = d["X"], d["lam"]
    dw = nm.deriv(nm.pad(np.load(chain)["x6b"], N))
    e6 = np.zeros(2 * N + 1)
    e6[N + 6] = 1
    lc = np.zeros(2 * N + 1)
    res = {}
    for i in idx:
        t0 = time.time()
        x, lam = nm.pad(X[i], N), float(lams[i])
        xn, ln, bn, r = br.newton(x, lam, np.arange(2 * N + 1), [(e6, 0.0, 0.0), (lc, 1.0, lam)], psi=dw)
        res[f"x{i}"], res[f"lam{i}"] = xn, ln
        print(f"i={i} c={np.sqrt(ln):.10f} res={r:.1e} beta={bn:.1e} [{time.time() - t0:.0f}s]", flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], [int(a) for a in sys.argv[5:]])
