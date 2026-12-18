"""Junctions of the chain of segments on water of finite depth (rigorous): the solution curves of the segment
proofs of nsw/verify_hseg.py at one depth h join into one continuous curve from the flat surface to the wave
of the curve of nsw/verify_dseg.py at mu = exp(-2h).

The junctions between segments are those of nsw/verify_chain.py (the systems are those of the deep-water chain
with |D| replaced by K_h, and the junction argument does not use the symbol), with the structure checks of that
program.  The last stage has a fifth segment that reaches lam_1 (CHAIN_H).  Every segment must be proved at the
same depth h with the current programs, with the checks of the lemma on finite depth (regular, graph, bottom).

The end.  A segment proof of nsw/verify_dseg.py at the fixed lam gives, for every t, exactly one zero
(w(t), beta(t)) of (F_{h(t)}(w, lam) + beta sin 6u, b_6(w)) with ||w(t) - wbar(t)||_X + |beta(t)| <= r, where
mu(t) = exp(-2 h(t)) is affine in t.  At the ball t* with mu(t*) = exp(-2h) the depth is h, and x = (w(t*), lam,
beta(t*)) is a zero of the original system of the last stage at a = ell(w(t*)): so x = z(t') for the parameter t'
of the last segments with c(t') = ell(x), as soon as sup ||zbar(t') - xbar|| + r < r_u (xbar = (wbar(t*), lam, 0),
and the modes of wbar above N add their X-norm to the distance).

Usage: python -m nsw.verify_hchain SEGDIR DSEG out.json    (DSEG: the stem of the depth segment, e.g. data/dseg/d1)
"""
import json
import sys

import numpy as np
from flint import arb, ctx

from . import cheb
from . import depth as dp
from . import nk
from .trig import lower, upper
from .verify_chain import CHAIN, center, check_properties, check_structure, end_of, junction, start_of, t_ball
from .verify_seg import parse_cls

# the segments at the fixed depth: those of the deep-water chain, and p6b_04 at the end of the last stage
CHAIN_H = CHAIN[:-1] + [(CHAIN[-1][0], CHAIN[-1][1] + ["p6b_04"])]


def current_code(code, name=""):
    """Assert that the recorded checksums of the programs are those of the files in nsw/."""
    nk.current_code(code, name)


def load_seg(segdir, name, stage, depth):
    npz, js = f"{segdir}/{name}.npz", f"{segdir}/{name}.json"
    d = np.load(npz)
    with open(js) as fh:
        res = json.load(fh)
    assert res["proved"], name
    assert res["input_sha256"] == nk.sha256(npz), f"{name}: the proof is not of this file"
    assert str(d["stage"]) == stage, name
    assert float(d["h"]) == depth and res["depth"] == depth, f"{name}: not at the depth {depth}"
    assert res["bottom"], f"{name}: the bottom condition is not proved"
    check_properties(name, stage, str(d["form"]), res)
    current_code(res["code_sha256"], name)
    return dict(name=name, form=str(d["form"]), a0=float(d["a0"]), a1=float(d["a1"]), rho=float(d["rho"]),
                ell=d["ell"], P=d["P"], R=d["R"], L=d["LAM"], phase=bool(d["phase"]), r=float(res["r"]),
                ru=float(res["r_unique"]), N=int(res["N"]), code=res["code_sha256"],
                clsP=parse_cls(str(d["clsP"])), clsR=parse_cls(str(d["clsR"])))


def point_values(seg, depth):
    """Enclosures of lam, of the speed c (c^2 = (lam - 2w)((1 + K_h w)^2 + w'^2) at u = 0, lemma on finite depth)
    and of the mean depth h - a_0 at the zero of a desingularized segment at s = 0, w = p, with
    ||w - wbar||_X <= r and |lam - lambar| <= r: |w(0) - wbar(0)| <= r, |K_h(w - wbar)(0)| <= coth(h) r and
    |(w - wbar)'(0)| <= r."""
    c = center(seg, arb(-1))
    pm, pr = c["p"]
    lm, lr = c["lam"]
    M = (len(pm) - 1) // 2
    rb = arb(0, seg["r"])
    co = [arb(float(pm[i]), float(pr[i])) for i in range(len(pm))]
    lam = arb(float(lm[0]), float(lr[0])) + rb
    w0 = sum(co[:M + 1], arb(0)) + rb
    Kw0 = sum((dp.sigma(k, depth) * co[k] for k in range(1, M + 1)), arb(0)) + arb(0, upper(arb(dp.coth_upper(depth))
                                                                                          * arb(seg["r"])))
    dw0 = sum((arb(k) * co[M + k] for k in range(1, M + 1)), arb(0)) + rb
    cc = ((lam - 2 * w0) * ((1 + Kw0) * (1 + Kw0) + dw0 * dw0)).sqrt()   # x * x: x ** 2 is nan if 0 is in x
    dep = arb(depth) - co[0] + rb
    assert all(v.is_finite() for v in (lam, cc, dep)), "an enclosure is not finite"
    return dict(lam=[lower(lam), upper(lam)], sqrt_lam=[lower(lam.sqrt()), upper(lam.sqrt())], c=[lower(cc), upper(cc)],
                mean_depth=[lower(dep), upper(dep)])


def main(segdir, dseg, out):
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    depth = float(np.load(f"{segdir}/{CHAIN_H[0][1][0]}.npz")["h"])
    stages = [(name, [load_seg(segdir, s, name, depth) for s in segs]) for name, segs in CHAIN_H]
    codes = {json.dumps(s["code"], sort_keys=True) for _, segs in stages for s in segs}
    assert len(codes) == 1, "the segments were proved with different code"
    check_structure(stages)
    say(f"depth h = {depth!r}")
    for name, segs in stages:
        say(f"{name}: " + ", ".join(f"{s['name']} ({s['form']} [{s['a0']:.6g}, {s['a1']:.6g}] r <= {s['r']:.2e}, "
                                    f"r_u >= {s['ru']:.2e})" for s in segs))
    points = {}
    for name, segs in stages[1:]:
        assert segs[0]["form"] == "desing" and segs[0]["a0"] == 0.0
        points[name] = point_values(segs[0], depth)
        v = points[name]
        say(f"bifurcation point of {name}: lam^(1/2) in [{v['sqrt_lam'][0]:.13f}, {v['sqrt_lam'][1]:.13f}], c in "
            f"[{v['c'][0]:.13f}, {v['c'][1]:.13f}], mean depth in [{v['mean_depth'][0]:.10f}, {v['mean_depth'][1]:.10f}]")
    res = []
    prev = None
    for name, segs in stages:
        if prev is not None:
            x, rho = start_of(segs[0])
            hits = [(s, T) for s in prev if s["form"] == "orig" for T in [t_ball(x, rho, s)] if T is not None]
            assert hits, f"{name}: the bifurcation point is in no segment of the previous stage"
            res.append(junction(x, rho, hits[0][0], hits[0][1], f"bifurcation point of {name}", say))
        for a, b in zip(segs[:-1], segs[1:]):
            assert b["form"] == "orig", f"{b['name']}: a desingularized segment can only start a stage"
            x, rho = end_of(a)
            same_ell = np.array_equal(a["ell"], b["ell"])
            exact = (same_ell and (a["form"] == "orig" and a["a1"] == b["a0"] or a["form"] == "desing"
                                   and arb(a["a1"]) * arb(a["rho"]) == arb(b["a0"])))
            T = arb(-1) if exact else t_ball(x, rho, b)
            assert T is not None, f"{a['name']} -> {b['name']}: the end point is not inside the next segment"
            res.append(junction(x, rho, b, T, f"{a['name']} -> {b['name']}", say))
        prev = segs
    # the wave of the curve in the depth at mu = exp(-2h)
    d = np.load(dseg + ".npz")
    with open(dseg + ".json") as fh:
        pr = json.load(fh)
    assert pr["proved"] and pr["input_sha256"] == nk.sha256(dseg + ".npz")
    for key in ("beta_zero", "nonsymmetric", "period_2pi", "regular", "graph", "bottom"):
        assert pr[key] is True, f"{dseg}: {key} is not proved"
    current_code(pr["code_sha256"], dseg)
    assert "verify_dseg.py" in pr["code_sha256"], f"{dseg}: not a result of verify_dseg.py"
    prec, ctx.prec = ctx.prec, 200                 # mu = exp(-2h) may be within 1e-16 of an end of the segment
    mu = (arb(-2) * arb(depth)).exp()
    mu0, mu1 = arb(float(d["mu0"])), arb(float(d["mu1"]))
    ts = (mu - (mu0 + mu1) / 2) / ((mu1 - mu0) / 2)
    ctx.prec = prec
    assert ts > -1 and ts < 1, "mu = exp(-2h) is not inside the depth segment"
    wm, wr = cheb.eval_coeffs(d["X"], ts)
    degs = {(s["P"].shape[1] - 1) // 2 for s in prev}
    assert len(degs) == 1, "the segments of the last stage have different numbers of modes"
    M, N = (len(wm) - 1) // 2, degs.pop()
    assert M >= N
    low = np.concatenate([wm[:N + 1], wm[M + 1:M + N + 1]])
    lowr = np.concatenate([wr[:N + 1], wr[M + 1:M + N + 1]])
    tail = arb(0)
    for k in range(N + 1, M + 1):
        tail += k * (abs(arb(float(wm[k]), float(wr[k]))) + abs(arb(float(wm[M + k]), float(wr[M + k]))))
    x = dict(p=(low, lowr), lam=(np.array([float(d["lam"])]), np.zeros(1)))
    rho = float(pr["r"])
    hits = [(s, T) for s in prev if s["form"] == "orig" for T in [t_ball(x, rho, s)] if T is not None]
    assert hits, "the wave of the curve in the depth is in no segment of the last stage"
    label = f"{dseg} at t* = -1 + [{lower(ts + 1):.3e}, {upper(ts + 1):.3e}] (mu = exp(-2h))"
    res.append(junction(x, rho, hits[0][0], hits[0][1], label, say, extra=upper(tail)))
    ok = all(j["ok"] for j in res)
    say(f"all junctions: {'OK' if ok else 'FAILED'}")
    with open(out, "w") as fh:
        json.dump(dict(depth=depth, chain=CHAIN_H, end=dseg, end_t=[lower(ts), upper(ts)], points=points, junctions=res, ok=ok,
                       log=log, code_sha256=nk.code_record(),
                       inputs={**{s["name"]: nk.sha256(f"{segdir}/{s['name']}.npz") for _, ss in stages for s in ss},
                               dseg + ".npz": nk.sha256(dseg + ".npz"), dseg + ".json": nk.sha256(dseg + ".json")},
                       results={f"{segdir}/{s['name']}.json": nk.sha256(f"{segdir}/{s['name']}.json")
                                for _, ss in stages for s in ss}),
                  fh, indent=1)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2], sys.argv[3]) else 1)
