"""Floating-point checks of a segment proof on water of finite depth (nsw/verify_hseg.py) at a few parameters t,
those of tests/test_seg.py with |D| replaced by K_h (the weights of the norms stay k).

1. The tail columns of T(t) - I have norm at most eps * j.
2. The solution of the segment's system with 3600 modes lies within the proved radius r of zbar(t).
3. On that solution w the number (lam - 2w)((1 + K_h w)^2 + w'^2), the constant c^2 of the lemma on finite depth,
   is constant on a grid up to its relative spread.
Run: python tests/test_hseg.py data/hseg/p6b_01.npz data/hseg/p6b_01.json [data/hseg/tests.json [N2]]"""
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


def main(path, cert, record=None, N2=3600, ts=(-1.0, -0.43, 0.27, 1.0)):
    d = np.load(path)
    c = json.load(open(cert))
    h = float(d["h"])
    assert c["depth"] == h

    def kvec_h(n):
        k = kdeep(n)
        out = k.copy()
        nz = k > 0
        out[nz] = k[nz] / np.tanh(k[nz] * h)
        return out

    nm.kvec = kvec_h
    clsP, clsR, phase = parse_cls(str(d["clsP"])), parse_cls(str(d["clsR"])), bool(d["phase"])
    Pc, Rc, Lc, Gc, ell = d["P"], d["R"], d["LAM"], d["G"], d["ell"]
    a0, a1, rho, form = float(d["a0"]), float(d["a1"]), float(d["rho"]), str(d["form"])
    M, Mg, N = nm.nmodes(Pc[0]), nm.nmodes(Gc[0]), c["N"]
    N2 = int(N2)
    zero = np.zeros(2 * N2 + 1)
    S = (System(N2, clsP, clsR, phase, zero, nm.pad(ell, N2)) if form == "desing"
         else System(N2, clsP, clsR, phase, nm.pad(ell, N2), zero))
    kw2 = np.maximum(kdeep(N2), 1)
    big = N + 2 * M + 2 * Mg + 400                 # the products g L h_j have the degree j + M + Mg
    kwb = np.maximum(kdeep(big), 1)
    rowsP = np.zeros(2 * big + 1, dtype=bool)
    for kind2, mod2, res2 in clsP:
        k = np.arange(big + 1) if kind2 == "cos" else np.arange(1, big + 1)
        k = k[np.isin(k % mod2, res2)]
        rowsP[k if kind2 == "cos" else big + k] = True
    worst_tail, worst_dist, worst_spread = 0.0, 0.0, 0.0
    for t in ts:
        x = (a0 + a1) / 2 + (a1 - a0) / 2 * t
        s, cc = (x, rho) if form == "desing" else (0.0, x)
        p, r = eval_float(Pc, t), eval_float(Rc, t)
        lam, g = float(eval_float(Lc[:, None], t)[0]), eval_float(Gc, t)
        # 1. tail columns (nm.Dabs is K_h here)
        P, Rr, G = nm.pad(p, big), nm.pad(r, big), nm.pad(g, big)
        W = P + s * Rr
        for j in [N + 1, N + 2, N + 50, N + 1000, N + M + Mg, N + M + Mg + 300]:
            for cls, inP in [(cl, True) for cl in clsP] + [(cl, False) for cl in clsR]:
                kind_, mod, res = cls
                if j % mod not in res:
                    continue
                hj = np.zeros(2 * big + 1)
                hj[j if kind_ == "cos" else big + j] = 1.0
                base = P if inP else W
                Lh = lam * nm.Dabs(hj) - hj - nm.mul(hj, nm.Dabs(base)) - nm.mul(base, nm.Dabs(hj)) \
                    - nm.Dabs(nm.mul(base, hj))
                col = nm.mul(G, Lh) / kwb - hj
                if inP and len(clsR):
                    col = col + nm.mul(G, d2F(hj, Rr)) / kwb
                if not inP:
                    col = np.where(rowsP, s * col, col)
                worst_tail = max(worst_tail, (np.abs(col) * kwb).sum() / j)
        # 2. the solution with more modes
        zbar = S.pack(nm.pad(p, N2), nm.pad(r, N2), lam, 0.0)
        z, res = S.newton(zbar, s, cc)
        p2, r2, lam2, beta2 = S.split(z)
        dist = ((np.abs(nm.pad(p, N2) - p2) + np.abs(nm.pad(r, N2) - r2)) * kw2).sum() + abs(lam2 - lam) + abs(beta2)
        worst_dist = max(worst_dist, dist)
        # 3. c^2 on the solution (depth.bernoulli applies the symbol itself to the deep-water kvec)
        nm.kvec = kdeep
        B = dp.bernoulli(p2 + s * r2, lam2, h)
        nm.kvec = kvec_h
        spread = (B.max() - B.min()) / B.mean()
        worst_spread = max(worst_spread, float(spread))
        print(f"t = {t:+.2f}: residual {res:.1e}, distance with {N2} modes {dist:.3e}, c^2 = {B.mean():.12f} "
              f"with relative spread {spread:.1e}", flush=True)
    nm.kvec = kdeep
    print(f"{path}: h = {h}, max_j ||(T - I) e_j|| / j = {worst_tail:.4f} (eps = {c['eps']:.4f}); "
          f"max distance {worst_dist:.3e} (r = {c['r']:.3e}); max spread of c^2 {worst_spread:.1e}")
    assert worst_tail <= c["eps"] and worst_dist <= c["r"]
    if record:
        rows = json.load(open(record)) if os.path.exists(record) else []
        rows = [x for x in rows if x["data"] != path]
        rows.append(dict(data=path, sha256=nk.sha256(path), depth=h, ts=list(ts), N2=N2, tail=worst_tail,
                         eps=c["eps"], dist=worst_dist, r=c["r"], bernoulli_spread=worst_spread))
        rows.sort(key=lambda x: x["data"])
        with open(record + ".new", "w") as fh:
            json.dump(rows, fh, indent=1)
        os.replace(record + ".new", record)


if __name__ == "__main__":
    main(*sys.argv[1:5])
