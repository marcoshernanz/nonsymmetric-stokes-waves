"""Floating-point checks of the theory behind the proof at a verified point.

1. The columns j > N of T - I have X-norm at most eps * j (computed directly with the FFT).
2. A Galerkin solution with more modes lies within the proved radius of wbar.
Run: python tests/test_tail.py data/proof/p6a_i6.npz data/proof/p6a_i6.json [data/proof/tests.json [M2]]
With the third argument the results are recorded in that file (one entry per data file). M2 (default 3600) is the
number of modes of the Galerkin solution."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br, nk  # noqa: E402


def main(path, cert, record=None, M2=3600):
    d = np.load(path)
    x, lam, g = d["x"], float(d["lam"]), d["g"]
    c = json.load(open(cert))
    M, Mg, N = nm.nmodes(x), nm.nmodes(g), c["N"]
    big = N + M + Mg + 400 + M
    X, Gb = nm.pad(x, big), nm.pad(g, big)
    kw = np.maximum(nm.kvec(big), 1)
    worst = 0.0
    for j in [N + 1, N + 2, N + 50, N + 1000, N + M + Mg, N + M + Mg + 300]:
        for typ in (0, 1):
            e = np.zeros(2 * big + 1)
            e[j if typ == 0 else big + j] = 1.0
            Le = lam * nm.Dabs(e) - e - nm.mul(e, nm.Dabs(X)) - nm.mul(X, nm.Dabs(e)) - nm.Dabs(nm.mul(X, e))
            col = nm.mul(Gb, Le) / kw - e
            worst = max(worst, (np.abs(col) * kw).sum() / j)
    print(f"max_j ||(T - I) e_j||_X / j = {worst:.4f}  (eps = {c['eps']:.4f})")
    assert worst <= c["eps"]
    # Galerkin solution with more modes
    M2 = int(M2)
    x2 = nm.pad(x, M2)
    e6 = np.zeros(2 * M2 + 1)
    e6[M2 + 6] = 1
    lc = np.zeros(2 * M2 + 1)
    x2, _, _, res = br.newton(x2, lam, np.arange(2 * M2 + 1), [(e6, 0.0, 0.0), (lc, 1.0, lam)], psi=e6.copy())
    diff = nm.pad(x, M2) - x2
    dX = (np.abs(diff) * np.maximum(nm.kvec(M2), 1)).sum()
    print(f"||w_{M2} - wbar||_X = {dX:.3e}  (proved radius r = {c['r']:.3e}); residual {res:.1e}")
    assert dX <= c["r"]
    if record:
        entries = json.load(open(record)) if os.path.exists(record) else []
        entries = [e for e in entries if e["data"] != path]
        entries.append(dict(data=path, sha256=nk.sha256(path), M2=M2, tail=worst, eps=c["eps"], dist=float(dX),
                            r=c["r"]))
        entries.sort(key=lambda e: e["data"])
        with open(record + ".tmp", "w") as fh:
            json.dump(entries, fh, indent=1)
        os.replace(record + ".tmp", record)


if __name__ == "__main__":
    main(*sys.argv[1:5])
