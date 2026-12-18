"""Junctions of the bifurcation points in the depth (rigorous): the zeros of the segment proofs of
nsw/verify_bdepth.py of one stage join into one continuous curve mu -> z(mu) of zeros of the desingularized system
at s = 0 for mu in [0, mu1 of the last segment], which at mu = 0 is the bifurcation point on deep water and at
mu = exp(-2h) the bifurcation point at the depth h of the chain of nsw/verify_hseg.py.

A junction holds if the zero of the source at the junction parameter, which lies within r of the source center, lies
within the radius of uniqueness r_+ of the target center for the same system:
- deep water: the zero of the first segment at t = -1 (mu = 0) and the desingularized segment of the stage on deep
  water (data/seg/<stage>_00, nsw/verify_seg.py) at its t = -1, where s = 0;
- consecutive segments: the zero of one at t = 1 and the next at t = -1 (the same mu);
- the fixed depth h: the zero of the segment that contains mu = exp(-2h), at the parameter t* enclosed with 200
  bits, and the desingularized segment of the stage at the depth h (data/hseg/<stage>_00, nsw/verify_hseg.py) at
  its t = -1, where s = 0.
The segments cover [0, e^-2] (the double mu1 of the last one exceeds e^-2), and the program checks for each
segment the conditions of the lemma on finite depth, a_6 != 0 at P6b and the minimal periods (the gcd of the indices
of the modes of p, and of p and r, bounded away from zero).
In each case the condition is sup_T ||zbar_source(t) - zbar_target(t')|| + r_source < r_+(target) in the norm
||p||_X + ||r||_X + |lam| + |beta| (beta = 0 at all centers), and the two data files describe the same system (stage,
classes, ell and rho).

The program also encloses the speed and the mean depth at the zeros at the depths in ENDS: lam, the speed c with
c^2 = (lam - 2p)((1 + K_h p)^2 + p'^2) at u = 0 (lemma on finite depth) and h - a_0(p), with ||p - pbar||_X <= r,
|lam - lambar| <= r, |K_h (p - pbar)(0)| <= coth(h) r.

Usage: python -m nsw.verify_bchain STAGE out.json    (the segments data/bdepth/STAGE_d0, _d1, _d2)
"""
import json
import sys

import numpy as np
from flint import arb, ctx

from . import cheb
from . import depth as dp
from . import nk
from . import opblocks as ob
from .trig import lower, upper
from .verify_chain import check_properties
from .verify_dseg import xnorm_diff

SEGS = ["d0", "d1", "d2"]
# the gcd of the indices of the nonzero modes: of p (minimal period 2 pi / gcd of the class P) and of p and r
# together (that of P + R, the minimal period of p + s r for s != 0, since p and r have no basis function in common)
PERIOD_P = {"p3": 6, "p36": 2, "p6b": 1}
PERIOD_PR = {"p3": 2, "p36": 1, "p6b": 1}
HFIXED = 2.0                                   # the depth of the chain in data/hseg
ENDS = [1.0]                                   # depths at which the speed and the mean depth are enclosed


def center_at(d, tb):
    """The center (p, r, lam) of a segment at the ball t, as lists of balls (p and r in full layouts)."""
    T = cheb.T_values(tb, d["P"].shape[0] - 1)
    p = [sum((arb(float(d["P"][k, i])) * T[k] for k in range(len(T))), arb(0)) for i in range(d["P"].shape[1])]
    r = [sum((arb(float(d["R"][k, i])) * T[k] for k in range(len(T))), arb(0)) for i in range(d["R"].shape[1])]
    lam = sum((arb(float(d["LAM"][k])) * T[k] for k in range(len(T))), arb(0))
    return p, r, lam


def dist(a, b):
    """||p_a - p_b||_X + ||r_a - r_b||_X + |lam_a - lam_b| (beta = 0 at both centers)."""
    return upper(xnorm_diff(a[0], b[0]) + xnorm_diff(a[1], b[1]) + abs(a[2] - b[2]))


def same_system(d, e):
    """The two data files describe the desingularized system of the same stage with the same ell and rho."""
    M1, M2 = ob.nmodes(d["ell"]), ob.nmodes(e["ell"])
    Mx = max(M1, M2)

    def pad(v, M):
        out = np.zeros(2 * Mx + 1)
        out[:M + 1] = v[:M + 1]
        out[Mx + 1:Mx + M + 1] = v[M + 1:]
        return out
    return (str(d["stage"]) == str(e["stage"]) and str(d["clsP"]) == str(e["clsP"])
            and str(d["clsR"]) == str(e["clsR"]) and bool(d["phase"]) == bool(e["phase"])
            and float(d["rho"]) == float(e["rho"]) and np.array_equal(pad(d["ell"], M1), pad(e["ell"], M2)))


def locate(loaded, h):
    """The segment and the ball t* (200 bits) with mu(t*) = exp(-2h) strictly inside (-1, 1)."""
    prec, ctx.prec = ctx.prec, 200
    try:
        mu = (-2 * arb(h)).exp()
        for seg in loaded:
            m0, m1 = arb(float(seg["d"]["mu0"])), arb(float(seg["d"]["mu1"]))
            ts = (mu - (m0 + m1) / 2) / ((m1 - m0) / 2)
            if ts > -1 and ts < 1:
                return seg, ts
    finally:
        ctx.prec = prec
    raise AssertionError(f"mu = exp(-2 * {h}) is not inside a segment")


def point_values(seg, ts, h):
    """Enclosures of lam, lam^(1/2), the speed c and the mean depth h - a_0(p) at the zero at the ball t."""
    p, _, lam = center_at(seg["d"], ts)
    M = (len(p) - 1) // 2
    r = seg["res"]["r"]
    rb = arb(0, r)
    lam = lam + rb
    w0 = sum(p[:M + 1], arb(0)) + rb
    Kw0 = (sum((dp.sigma(k, h) * p[k] for k in range(1, M + 1)), arb(0))
           + arb(0, upper(arb(dp.coth_upper(h)) * arb(r))))
    dw0 = sum((arb(k) * p[M + k] for k in range(1, M + 1)), arb(0)) + rb
    cc = ((lam - 2 * w0) * ((1 + Kw0) * (1 + Kw0) + dw0 * dw0)).sqrt()   # x * x: x ** 2 is nan if 0 is in x
    dep = arb(h) - p[0] + rb
    assert all(v.is_finite() for v in (lam, cc, dep)), "an enclosure is not finite"
    return dict(depth=h, segment=seg["name"], t=[lower(ts), upper(ts)], lam=[lower(lam), upper(lam)],
                sqrt_lam=[lower(lam.sqrt()), upper(lam.sqrt())], c=[lower(cc), upper(cc)],
                mean_depth=[lower(dep), upper(dep)])


def main(stage, out):
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    loaded = []
    for name in SEGS:
        npz, js = f"data/bdepth/{stage}_{name}.npz", f"data/bdepth/{stage}_{name}.json"
        d = np.load(npz)
        with open(js) as fh:
            res = json.load(fh)
        assert res["proved"] and res["input_sha256"] == nk.sha256(npz), npz
        nk.current_code(res["code_sha256"], npz)
        assert "verify_bdepth.py" in res["code_sha256"], f"{npz}: not a result of verify_bdepth.py"
        assert str(d["stage"]) == stage and str(d["form"]) == "desing0" and res["stage"] == stage, npz
        assert res["regular"] and res["graph"] and res["bottom"], npz
        assert stage != "p6b" or res["beta_zero"], npz
        mp, mr_ = res["nonzero_modes_of_p_le_12"], res["nonzero_modes_of_r_le_12"]
        assert mp and np.gcd.reduce(mp) == PERIOD_P[stage], f"{npz}: the minimal period of p is not proved"
        assert mr_ and np.gcd.reduce(sorted(set(mp) | set(mr_))) == PERIOD_PR[stage], f"{npz}: the minimal period"
        loaded.append(dict(name=npz, d=d, res=res))
        say(f"{npz}: mu in [{float(d['mu0'])!r}, {float(d['mu1'])!r}], r <= {res['r']:.3e}, r_+ >= "
            f"{res['r_unique']:.3e}")
    assert float(loaded[0]["d"]["mu0"]) == 0.0
    assert arb(float(loaded[-1]["d"]["mu1"])) > arb(-2).exp(), "the segments do not reach h = 1"
    rows = []
    ok = True

    def record(kind, src, tgt, T, dd, r_src, r_u):
        nonlocal ok
        good = bool(arb(dd) + arb(r_src) < arb(r_u))
        rows.append(dict(kind=kind, source=src, target=tgt, t=list(T), dist=dd, r_source=r_src, r_unique=r_u,
                         ok=good))
        say(f"{kind}: {src} at t in [{T[0]:.17g}, {T[1]:.17g}] -> {tgt}: distance {dd:.3e} + r {r_src:.3e} < r_+ "
            f"{r_u:.3e}: {good}")
        ok = ok and good

    def load_other(npz, js, depth):
        d = np.load(npz)
        with open(js) as fh:
            res = json.load(fh)
        assert res["proved"] and res["input_sha256"] == nk.sha256(npz), npz
        nk.current_code(res["code_sha256"], npz)
        assert str(d["form"]) == "desing" and float(d["a0"]) == 0.0, npz
        # the properties that the theorems take from the first segment of the stage (as nsw/verify_chain.py and
        # nsw/verify_hchain.py require them of the same results)
        assert res["stage"] == stage and res["form"] == "desing", npz
        check_properties(npz, stage, "desing", res)
        assert res.get("depth") == depth, npz
        return d, res

    # deep water (mu = 0)
    deep_npz, deep_js = f"data/seg/{stage}_00.npz", f"data/seg/{stage}_00.json"
    dd_, dj = load_other(deep_npz, deep_js, None)
    first = loaded[0]
    assert same_system(first["d"], dd_)
    record("deep water", first["name"], deep_npz, (-1.0, -1.0),
           dist(center_at(first["d"], arb(-1)), center_at(dd_, arb(-1))), first["res"]["r"], dj["r_unique"])
    # consecutive segments
    for a, b in zip(loaded, loaded[1:]):
        assert float(a["d"]["mu1"]) == float(b["d"]["mu0"]) and same_system(a["d"], b["d"])
        record("next", a["name"], b["name"], (1.0, 1.0),
               dist(center_at(a["d"], arb(1)), center_at(b["d"], arb(-1))), a["res"]["r"], b["res"]["r_unique"])
    # the fixed depth
    fix_npz, fix_js = f"data/hseg/{stage}_00.npz", f"data/hseg/{stage}_00.json"
    df, fj = load_other(fix_npz, fix_js, HFIXED)
    assert float(df["h"]) == HFIXED and fj["bottom"]
    seg, ts = locate(loaded, HFIXED)
    assert same_system(seg["d"], df)
    record("fixed depth", seg["name"], fix_npz, (lower(ts), upper(ts)),
           dist(center_at(seg["d"], ts), center_at(df, arb(-1))), seg["res"]["r"], fj["r_unique"])
    # speeds and mean depths
    points = []
    for h in ENDS:
        seg, ts = locate(loaded, h)
        v = point_values(seg, ts, h)
        points.append(v)
        say(f"at h = {h:g}: lam^(1/2) in [{v['sqrt_lam'][0]:.13f}, {v['sqrt_lam'][1]:.13f}], c in [{v['c'][0]:.13f}, "
            f"{v['c'][1]:.13f}], mean depth in [{v['mean_depth'][0]:.10f}, {v['mean_depth'][1]:.10f}]")
    files = [x["name"] for x in loaded] + [x["name"][:-4] + ".json" for x in loaded]
    files += [deep_npz, deep_js, fix_npz, fix_js]
    res = dict(ok=ok, stage=stage, junctions=rows, points=points, inputs={f: nk.sha256(f) for f in files},
               code_sha256=nk.code_record(), log=log)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    say(f"all junctions: {'OK' if ok else 'FAILED'}")
    return res


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2])["ok"] else 1)
