"""Floating-point checks of a proof of a segment in the depth (nsw/verify_dseg.py), at several parameters t.

At each t, with h = -log(mu(t))/2 and the exact symbol k coth(k h) (not the polynomial of the proof):
1. The columns j > N of T - I have X-norm at most eps * j (computed directly with the FFT).
2. A Galerkin solution with 3600 modes lies within the proved radius r of wbar(t).
3. On that solution (lam - 2w)((1 + K_h w)^2 + w'^2) is constant on a grid up to the truncation error.
Run: python tests/test_dseg.py data/dseg/d0.npz data/dseg/d0.json [data/dseg/tests.json]
With the third argument the results are recorded in that file (one entry per data file)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import cheb, nk, numerics as nm, depth as dp  # noqa: E402

TS = [-1.0, -0.43, 0.27, 1.0]


def main(path, cert, record=None, M2=3600):
    d = np.load(path)
    Xc, Gc, lam = d["X"], d["G"], float(d["lam"])
    mu0, mu1 = float(d["mu0"]), float(d["mu1"])
    c = json.load(open(cert))
    M, Mg, N = nm.nmodes(Xc[0]), nm.nmodes(Gc[0]), c["N"]
    tails, dists, spreads = [], [], []
    for t in TS:
        mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
        h = np.inf if mu == 0 else -0.5 * np.log(mu)
        x, g = cheb.eval_float(Xc, t), cheb.eval_float(Gc, t)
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
        x2, beta, res = dp.newton(nm.pad(x, M2), lam, h)
        dX = (np.abs(nm.pad(x, M2) - x2) * np.maximum(nm.kvec(M2), 1)).sum() + abs(beta)
        B = dp.bernoulli(x2, lam, h)
        spread = (B.max() - B.min()) / B.mean()
        print(f"t = {t:+.2f} (h = {h:.4f}): tail {worst:.4f} (eps {c['eps']:.4f}); ||w_{M2} - wbar||_X + |beta| = "
              f"{dX:.3e} (r = {c['r']:.3e}), residual {res:.1e}; c^2 = {B.mean():.12f}, relative spread {spread:.1e}",
              flush=True)
        assert worst <= c["eps"] and dX <= c["r"]
        tails.append(worst)
        dists.append(dX)
        spreads.append(float(spread))
    if record:
        entries = json.load(open(record)) if os.path.exists(record) else []
        entries = [e for e in entries if e["data"] != path]
        entries.append(dict(data=path, sha256=nk.sha256(path), M2=M2, ts=TS, tail=max(tails), eps=c["eps"],
                            dist=max(dists), r=c["r"], bernoulli_spread=max(spreads)))
        entries.sort(key=lambda e: e["data"])
        with open(record + ".tmp", "w") as fh:
            json.dump(entries, fh, indent=1)
        os.replace(record + ".tmp", record)


if __name__ == "__main__":
    main(*sys.argv[1:4])
