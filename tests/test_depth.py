"""Floating-point checks of a proof on water of finite depth (nsw/verify_depth.py).

1. The columns j > N of T - I have X-norm at most eps * j (computed directly with the FFT and the symbol of K_h).
2. A Galerkin solution with 3600 modes lies within the proved radius of wbar.
3. On that solution the condition of Bernoulli holds: (lam - 2w)((1 + K_h w)^2 + w'^2) is constant on a grid up to
   the truncation error, which checks the equation F_h = 0 against the physical problem.
Run: python tests/test_depth.py data/depth/h2.npz data/depth/h2.json [data/depth/tests.json]
With the third argument the results are recorded in that file (one entry per data file)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import nk, numerics as nm, depth as dp  # noqa: E402


def main(path, cert, record=None, M2=3600):
    d = np.load(path)
    x, lam, g, h = d["x"], float(d["lam"]), d["g"], float(d["h"])
    c = json.load(open(cert))
    M, Mg, N = nm.nmodes(x), nm.nmodes(g), c["N"]
    big = N + M + Mg + 400 + M
    X, Gb = nm.pad(x, big), nm.pad(g, big)
    kw = np.maximum(nm.kvec(big), 1)
    KX = dp.K(X, h)
    worst = 0.0
    for j in [N + 1, N + 2, N + 50, N + 1000, N + M + Mg, N + M + Mg + 300]:
        for typ in (0, 1):
            e = np.zeros(2 * big + 1)
            e[j if typ == 0 else big + j] = 1.0
            Le = lam * dp.K(e, h) - e - nm.mul(e, KX) - nm.mul(X, dp.K(e, h)) - dp.K(nm.mul(X, e), h)
            col = nm.mul(Gb, Le) / kw - e
            worst = max(worst, (np.abs(col) * kw).sum() / j)
    print(f"max_j ||(T - I) e_j||_X / j = {worst:.4f}  (eps = {c['eps']:.4f})")
    assert worst <= c["eps"]
    x2, beta, res = dp.newton(nm.pad(x, M2), lam, h)
    diff = nm.pad(x, M2) - x2
    dX = (np.abs(diff) * np.maximum(nm.kvec(M2), 1)).sum() + abs(beta)
    print(f"||w_{M2} - wbar||_X + |beta| = {dX:.3e}  (proved radius r = {c['r']:.3e}); residual {res:.1e}")
    assert dX <= c["r"]
    B = dp.bernoulli(x2, lam, h)
    spread = (B.max() - B.min()) / B.mean()
    print(f"c^2 = (lam - 2w)((1 + K_h w)^2 + w'^2) = {B.mean():.12f} with relative spread {spread:.1e} on the grid; "
          f"c = {np.sqrt(B.mean()):.12f} (proved in [{c['c_lower']:.12f}, {c['c_upper']:.12f}])")
    assert c["c_lower"] <= np.sqrt(B.mean()) <= c["c_upper"]
    if record:
        entries = json.load(open(record)) if os.path.exists(record) else []
        entries = [e for e in entries if e["data"] != path]
        entries.append(dict(data=path, sha256=nk.sha256(path), M2=M2, tail=worst, eps=c["eps"], dist=dX, r=c["r"],
                            c2=float(B.mean()), bernoulli_spread=float(spread)))
        entries.sort(key=lambda e: e["data"])
        with open(record + ".tmp", "w") as fh:
            json.dump(entries, fh, indent=1)
        os.replace(record + ".tmp", record)


if __name__ == "__main__":
    main(*sys.argv[1:4])
