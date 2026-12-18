"""Floating-point checks of a proof of a bifurcation point as a curve in the depth (nsw/verify_bdepth.py), at
several parameters t.

At each t, with h = -log(mu(t))/2 and the exact symbol k coth(k h) (not the polynomial of the proof):
1. The tail columns of T(t) - I (the desingularized system at s = 0) have X-norm at most eps * j.
2. The zero of the desingularized system at s = 0 with 3600 modes lies within the proved radius r of zbar(t).
3. On its wave p the number (lam - 2p)((1 + K_h p)^2 + p'^2), the constant c^2 of the lemma on finite depth, is
   constant on a grid up to its relative spread.
Run: python tests/test_bdepth.py data/bdepth/p6b_d0.npz data/bdepth/p6b_d0.json [data/bdepth/tests.json [N2]]
With the third argument the results are recorded in that file (one entry per data file)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import nk  # noqa: E402
from nsw import depth as dp  # noqa: E402
from nsw import numerics as nm  # noqa: E402
from nsw.cheb import eval_float  # noqa: E402
from nsw.desing import d2F  # noqa: E402
from nsw.segment import System  # noqa: E402
from nsw.verify_seg import parse_cls  # noqa: E402

kdeep = nm.kvec
TS = (-1.0, -0.43, 0.27, 1.0)


def main(path, cert, record=None, N2=3600):
    d = np.load(path)
    c = json.load(open(cert))
    assert c["proved"] and c["input_sha256"] == nk.sha256(path)
    mu0, mu1 = float(d["mu0"]), float(d["mu1"])
    clsP, clsR, phase = parse_cls(str(d["clsP"])), parse_cls(str(d["clsR"])), bool(d["phase"])
    Pc, Rc, Lc, Gc, ell, rho = d["P"], d["R"], d["LAM"], d["G"], d["ell"], float(d["rho"])
    M, Mg, N = nm.nmodes(Pc[0]), nm.nmodes(Gc[0]), c["N"]
    N2 = int(N2)
    S = System(N2, clsP, clsR, phase, np.zeros(2 * N2 + 1), nm.pad(ell, N2))
    kw2 = np.maximum(kdeep(N2), 1)
    big = N + 2 * M + 2 * Mg + 400                 # the products g L_p h_j have the degree j + M + Mg
    kwb = np.maximum(kdeep(big), 1)
    tails, dists, spreads = [], [], []
    for t in TS:
        mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
        h = np.inf if mu == 0 else -0.5 * np.log(mu)

        def kvec_mu(n):
            k = kdeep(n)
            if mu == 0:
                return k
            out = k.astype(float).copy()
            nz = k > 0
            out[nz] = k[nz] / np.tanh(k[nz] * h)
            return out

        nm.kvec = kvec_mu                       # nm.Dabs and d2F apply K_h
        p, r = eval_float(Pc, t), eval_float(Rc, t)
        lam, g = float(eval_float(Lc[:, None], t)[0]), eval_float(Gc, t)
        # 1. the tail columns: L_p h_j in the rows of its class, and D^2F[r, h_j] in R for h_j in P
        P, Rr, G = nm.pad(p, big), nm.pad(r, big), nm.pad(g, big)
        worst = 0.0
        for j in [N + 1, N + 2, N + 50, N + 1000, N + M + Mg, N + M + Mg + 300]:
            for cls, inP in [(cl, True) for cl in clsP] + [(cl, False) for cl in clsR]:
                kind_, mod, res = cls
                if j % mod not in res:
                    continue
                hj = np.zeros(2 * big + 1)
                hj[j if kind_ == "cos" else big + j] = 1.0
                Lh = lam * nm.Dabs(hj) - hj - nm.mul(hj, nm.Dabs(P)) - nm.mul(P, nm.Dabs(hj)) - nm.Dabs(nm.mul(P, hj))
                col = nm.mul(G, Lh) / kwb - hj
                if inP:
                    col = col + nm.mul(G, d2F(hj, Rr)) / kwb
                worst = max(worst, (np.abs(col) * kwb).sum() / j)
        # 2. the zero with more modes
        zbar = S.pack(nm.pad(p, N2), nm.pad(r, N2), lam, 0.0)
        z, res = S.newton(zbar, 0.0, rho)
        p2, r2, lam2, beta2 = S.split(z)
        dist = ((np.abs(nm.pad(p, N2) - p2) + np.abs(nm.pad(r, N2) - r2)) * kw2).sum() + abs(lam2 - lam) + abs(beta2)
        # 3. c^2 on the wave p (depth.bernoulli applies the symbol itself to the deep-water kvec)
        nm.kvec = kdeep
        B = dp.bernoulli(p2, lam2, h)
        spread = (B.max() - B.min()) / B.mean()
        print(f"t = {t:+.2f} (h = {h:.4f}): tail {worst:.4f} (eps {c['eps']:.4f}); distance with {N2} modes "
              f"{dist:.3e} (r = {c['r']:.3e}), residual {res:.1e}; c^2 = {B.mean():.12f}, relative spread "
              f"{spread:.1e}", flush=True)
        assert worst <= c["eps"] and dist <= c["r"]
        tails.append(worst)
        dists.append(dist)
        spreads.append(float(spread))
    nm.kvec = kdeep
    if record:
        entries = json.load(open(record)) if os.path.exists(record) else []
        entries = [e for e in entries if e["data"] != path]
        entries.append(dict(data=path, sha256=nk.sha256(path), N2=N2, ts=list(TS), tail=max(tails), eps=c["eps"],
                            dist=max(dists), r=c["r"], bernoulli_spread=max(spreads)))
        entries.sort(key=lambda e: e["data"])
        with open(record + ".tmp", "w") as fh:
            json.dump(entries, fh, indent=1)
        os.replace(record + ".tmp", record)


if __name__ == "__main__":
    main(*sys.argv[1:5])
