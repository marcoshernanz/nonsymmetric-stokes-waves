"""Junctions of the chain of segments (rigorous): the solution curves of the segment proofs join into one
continuous curve from the flat surface to the non-symmetric wave of data/proof/p6a_i6.

A segment proof (nsw/verify_seg.py) gives, for every t in [-1, 1], exactly one zero z(t) of its system
H(., t) in the open ball of radius r_u about zbar(t), and ||z(t) - zbar(t)|| <= r.  If x is a zero of
H(., t*) for some t* in a set T and ||x - xbar|| <= rho, then x = z(t*) as soon as

    sup_{t in T} ||zbar(t) - xbar|| + rho < r_u.

In an original system ("orig") the parameter is c(t) = ell(x), so t* lies in the ball
T = (ell(xbar) +- ||ell||_* rho - (a0 + a1)/2) / ((a1 - a0)/2), ||ell||_* = max_k |ell_k| / max(k, 1),
and we require T to lie in [-1, 1].  The junctions:

  * consecutive segments of one form with the same functional and a1 = a0': x = z_k(1), T = {-1};
  * desingularized -> original of one stage: x = (p + s r, lam, s beta) at s = s(1) solves the original
    system (the P-part plus s times the R-part is F(p + s r, lam) + s beta sin 6u), with
    rho = max(1, |s|) r; if the functional is the same, ell(x) = ell(p) + s ell(r) = s rho_ell exactly and
    T = {-1} when s rho_ell = a0';
  * every segment of a stage but the first uses the original system;
  * a stage -> the next: the zero of the desingularized system of the next stage at s = 0 (t = -1) has
    F(p, lam) = 0 (the quadratic terms carry s^2, and sin 6u is not in P), so x = (p, lam) solves the
    original system of the previous stage (its class contains P), rho = r;
  * the last segment -> data/proof/p6a_i6 (unknowns (w, beta), lam fixed): x = (w, lam, beta),
    rho = r of that proof (lam is exact).  If the center of that proof has more modes than the segment,
    the X-norm of its modes above N is added to the distance.

The program also checks the structure of the systems that the theorem uses (check_structure): the chain starts at
the flat surface, the classes P and R and the phase condition of each stage are those of nsw/segment.py (STAGES,
the table of the stages in the paper), and the class of the original systems of each stage is P + R of its
desingularized system and P of the next stage.  It checks that the centers p, r and lam of each segment have the same degree in t (the proof
reads the degree from p) and that each proof was made with the current programs (the recorded checksums).

Usage: python -m nsw.verify_chain out.json
"""
import json
import sys

import numpy as np
from flint import arb

from . import cheb
from . import mr
from . import nk
from . import opblocks as ob
from . import segment as sg
from .trig import lower, upper
from .verify_seg import in_cls, mr_add, mr_scale, parse_cls

CHAIN = [
    ("stokes", ["stokes_00", "stokes_01", "stokes_02", "stokes_03", "stokes_04", "stokes_05", "stokes_06"]),
    ("p3", ["p3_00", "p3_01", "p3_02"]),
    ("p36", ["p36_00", "p36_01", "p36_02", "p36_03", "p36_04"]),
    ("p6b", ["p6b_00", "p6b_01", "p6b_02", "p6b_03"]),
]
END = "data/proof/p6a_i6"
SEGDIR = "data/seg"


# the minimal period of the waves of a stage is 2 pi / PERIOD_INDEX (the gcd of the indices of nonzero modes)
PERIOD_INDEX = {"stokes": 6, "p3": 2, "p36": 1, "p6b": 1}


def check_properties(name, stage, form, res):
    """The properties of the solutions of a segment that the theorem of the chain uses, as proved by
    nsw/verify_seg.py (checks): lam - 2w > 0 and 1 + |D|w > 0 for all t; nonzero modes whose gcd gives the
    minimal period of the stage (for w = p + s r with s != 0: the modes of p and those of r); in the last stage
    a_6 != 0 (so beta = 0) and no center of symmetry (for s != 0)."""
    assert res["regular"] and res["graph"], f"{name}: regularity or graph property not proved"
    modes = set(res["nonzero_modes_le_12"])
    if form == "desing":
        modes |= set(res["nonzero_modes_of_r_le_12"])
        assert res["nonzero_modes_of_r_le_12"], f"{name}: no mode of r bounded away from zero"
    assert modes and np.gcd.reduce(sorted(modes)) == PERIOD_INDEX[stage], f"{name}: minimal period not proved"
    if stage == "p6b":
        assert res["beta_zero"], f"{name}: a_6 not bounded away from zero"
        assert res["nonsymmetric_for_s_nonzero" if form == "desing" else "nonsymmetric"], f"{name}: symmetry"


def class_mask(cls, n=60):
    """The basis functions cos ku (0 <= k <= n) and sin ku (1 <= k <= n) of a class (the classes are periodic in
    k with a period dividing 6)."""
    assert all(6 % mod == 0 for _, mod, _ in cls), "the comparison up to the mode n assumes moduli that divide 6"
    k = np.arange(n + 1)
    return np.concatenate([in_cls(k, 0, cls), in_cls(k[1:], 1, cls)])


def check_degrees(seg):
    """The centers p, r and lam have the same degree in t: nsw/verify_seg.py takes the degree from p."""
    P, R, L = seg["P"], seg["R"], seg["L"]
    assert R.shape == P.shape and L.shape == (P.shape[0],), f"{seg['name']}: p, r and lam have different degrees"


def current_code(name, code):
    """The recorded checksums of the programs of a proof are those of the files in nsw/."""
    nk.current_code(code, name)


def check_structure(stages):
    """The facts about the systems that the theorem of the chain uses: the chain starts at the flat surface (the
    desingularized system of the Stokes waves with P = {0} and ell = a_6, rho = 1, at s = 0); every stage starts
    with a desingularized system on the disjoint classes P and R of its stage (segment.STAGES), followed by
    original systems on P + R, all with the phase condition of the stage; and the class P of a stage is the class
    of the original systems of the previous stage."""
    first = stages[0][1][0]
    ell6 = np.zeros(len(first["ell"]))
    ell6[6] = 1.0
    assert first["form"] == "desing" and first["a0"] == 0.0 and first["rho"] == 1.0 and not first["clsP"]
    assert first["a1"] < 0, "the first segment does not run to s < 0 (the text: s runs from 0 to -0.01)"
    assert np.array_equal(first["ell"], ell6), "the first segment is not normalized by a_6"
    prev = None
    for name, segs in stages:
        for s in segs:
            check_degrees(s)
        d = segs[0]
        assert d["form"] == "desing", f"{name}: the stage does not start with a desingularized system"
        clsP, clsR, phase = sg.STAGES[name]
        assert d["clsP"] == clsP and d["clsR"] == clsR, f"{name}: the classes are not those of the stage"
        assert all(s["phase"] == phase for s in segs), f"{name}: the phase condition is not that of the stage"
        mp, mr_ = class_mask(d["clsP"]), class_mask(d["clsR"])
        assert mr_.any() and not (mp & mr_).any(), f"{name}: the classes P and R are not disjoint"
        for s in segs[1:]:
            assert s["form"] == "orig" and not s["clsR"] and np.array_equal(class_mask(s["clsP"]), mp | mr_), \
                f"{s['name']}: not the original system on P + R"
        if prev is not None:
            assert np.array_equal(mp, prev), f"{name}: P is not the class of the previous stage"
            assert d["a0"] == 0.0 and d["a1"] > 0 and d["rho"] == 1e-5, \
                f"{name}: the stage does not start at s = 0 with rho = 1e-5 and s increasing"
        prev = mp | mr_


def load_seg(name, stage):
    npz, js = f"{SEGDIR}/{name}.npz", f"{SEGDIR}/{name}.json"
    d = np.load(npz)
    with open(js) as fh:
        res = json.load(fh)
    assert res["proved"], name
    assert res["input_sha256"] == nk.sha256(npz), f"{name}: the proof is not of this file"
    assert str(d["stage"]) == stage, name
    check_properties(name, stage, str(d["form"]), res)
    current_code(name, res["code_sha256"])
    seg = dict(name=name, form=str(d["form"]), a0=float(d["a0"]), a1=float(d["a1"]), rho=float(d["rho"]),
               ell=d["ell"], P=d["P"], R=d["R"], L=d["LAM"], phase=bool(d["phase"]), r=float(res["r"]),
               ru=float(res["r_unique"]), N=int(res["N"]), clsP=parse_cls(str(d["clsP"])),
               clsR=parse_cls(str(d["clsR"])))
    check_degrees(seg)
    return seg


def param(seg, t):
    """s(t) or a(t) as a ball."""
    return (arb(seg["a0"]) + arb(seg["a1"])) / 2 + (arb(seg["a1"]) - arb(seg["a0"])) / 2 * t


def center(seg, t):
    """Midpoint-radius enclosures of zbar(t) = (p, r, lam), beta = 0, for a ball t."""
    p = cheb.eval_coeffs(seg["P"], t)
    r = cheb.eval_coeffs(seg["R"], t)
    lm, lr = cheb.eval_coeffs(seg["L"][:, None], t)
    return dict(p=p, r=r, lam=(lm, lr), beta=(np.zeros(1), np.zeros(1)))


def weights(n):
    return ob.kweight((0, (n - 1) // 2))


def norm_X(m, r):
    """Upper bound for the X-norm of a vector given by midpoints and radii (full real layout)."""
    return float(mr.col_norms(m[:, None], r[:, None], weights(len(m)), np.ones(1))[0])


def diff_norm(x, seg, t):
    """Upper bound for sup over t in the ball of ||zbar(t) - x|| in the norm of the unknowns of seg."""
    c = center(seg, t)
    out = arb(0)
    parts = ["p", "lam"] + (["r"] if seg["form"] == "desing" else []) + (["beta"] if seg["phase"] else [])
    for key in parts:
        cm, cr = c[key]
        xm, xr = x.get(key) or (np.zeros_like(cm), np.zeros_like(cm))
        dm, dr = mr_add(cm, cr, -xm, xr)
        if key in ("p", "r"):
            out += arb(norm_X(dm, dr))
        else:
            out += arb(float(abs(dm[0]) + dr[0])) * (1 + 2 * mr.U)
    if seg["form"] == "orig":
        assert x.get("r") is None
    return upper(out)


def ell_value(ell, xm, xr):
    """Ball containing ell(x) for x in the midpoint-radius vector."""
    v = arb(0)
    for i in np.nonzero(ell)[0]:
        v += arb(float(ell[i])) * arb(float(xm[i]), float(xr[i]))
    return v


def ell_dual(ell):
    return upper(arb(float((np.abs(ell) / weights(len(ell))).max())) * (1 + 2 * mr.U))


def junction(x, rho, seg, T, label, say, extra=0.0):
    d = upper(arb(diff_norm(x, seg, T)) + arb(extra)) if extra else diff_norm(x, seg, T)
    ok = bool(arb(d) + arb(rho) < arb(seg["ru"]))
    say(f"{label}: t* in [{lower(T):.12f}, {upper(T):.12f}] of {seg['name']}: ||zbar - xbar|| <= {d:.3e}, "
        f"rho = {rho:.3e}, r_u = {seg['ru']:.3e}  {'OK' if ok else 'FAILED'}")
    return dict(label=label, target=seg["name"], t_lo=lower(T), t_hi=upper(T), dist=d, rho=rho, r_unique=seg["ru"],
                ok=ok)


def t_ball(x, rho, seg):
    """The ball of parameters t with c(t) = ell(x), or None if it is not inside [-1, 1]."""
    assert seg["form"] == "orig"
    assert len(seg["ell"]) == len(x["p"][0]), f"{seg['name']}: ell and the point have different numbers of modes"
    lv = ell_value(seg["ell"], *x["p"]) + arb(0, upper(arb(ell_dual(seg["ell"])) * arb(rho)))
    t = (lv - (arb(seg["a0"]) + arb(seg["a1"])) / 2) / ((arb(seg["a1"]) - arb(seg["a0"])) / 2)
    return t if (t > -1 and t < 1) else None


def end_of(seg):
    """The zero at t = 1 as a solution of the original system: (xbar, rho)."""
    c = center(seg, arb(1))
    if seg["form"] == "orig":
        return dict(p=c["p"], lam=c["lam"], beta=c["beta"]), seg["r"]
    s = float(seg["a1"])
    rm, rr = mr_scale(s, 0.0, *c["r"])
    p = mr_add(*c["p"], rm, rr)
    return dict(p=p, lam=c["lam"], beta=c["beta"]), max(1.0, abs(s)) * seg["r"]


def start_of(seg):
    """The zero at s = 0 of a desingularized segment (a0 = 0) as a solution of the previous stage."""
    assert seg["form"] == "desing" and seg["a0"] == 0.0
    c = center(seg, arb(-1))
    return dict(p=c["p"], lam=c["lam"]), seg["r"]


def main(out):
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    stages = [(name, [load_seg(s, name) for s in segs]) for name, segs in CHAIN]
    check_structure(stages)
    for name, segs in stages:
        say(f"{name}: " + ", ".join(f"{s['name']} ({s['form']} [{s['a0']:.6g}, {s['a1']:.6g}] r <= {s['r']:.2e}, "
                                    f"r_u >= {s['ru']:.2e})" for s in segs))
    res = []
    prev = None
    for name, segs in stages:
        if prev is not None:                           # the bifurcation point on the previous stage
            x, rho = start_of(segs[0])
            hits = [(s, T) for s in prev if s["form"] == "orig" for T in [t_ball(x, rho, s)] if T is not None]
            assert hits, f"{name}: the bifurcation point is in no segment of the previous stage"
            res.append(junction(x, rho, hits[0][0], hits[0][1], f"bifurcation point of {name}", say))
        for a, b in zip(segs[:-1], segs[1:]):
            # end_of gives the end point as a solution of the original system: the next segment must use it
            assert b["form"] == "orig", f"{b['name']}: a desingularized segment can only start a stage"
            x, rho = end_of(a)
            same_ell = np.array_equal(a["ell"], b["ell"])
            exact = (same_ell and (a["form"] == "orig" and a["a1"] == b["a0"] or a["form"] == "desing"
                                   and arb(a["a1"]) * arb(a["rho"]) == arb(b["a0"])))
            T = arb(-1) if exact else t_ball(x, rho, b)
            assert T is not None, f"{a['name']} -> {b['name']}: the end point is not inside the next segment"
            res.append(junction(x, rho, b, T, f"{a['name']} -> {b['name']}", say))
        prev = segs
    # the point proof at the end
    d = np.load(END + ".npz")
    with open(END + ".json") as fh:
        pr = json.load(fh)
    assert pr["proved"] and pr["input_sha256"] == nk.sha256(END + ".npz")
    # the properties of the wave at the end that the theorems use, and the programs of its proof
    for key in ("beta_zero", "nonsymmetric", "period_2pi", "regular", "graph"):
        assert pr[key] is True, f"{END}: {key} is not proved"
    current_code(END, pr["code_sha256"])
    w = d["x"].astype(float)
    M, N = (len(w) - 1) // 2, prev[-1]["N"]
    assert M >= N and w[M + 6] == 0.0
    # the modes up to N in the layout of the segment, and the X-norm of the modes above N
    low = np.concatenate([w[:N + 1], w[M + 1:M + N + 1]])
    tail = arb(0)
    for k in range(N + 1, M + 1):
        tail += k * (abs(arb(w[k])) + abs(arb(w[M + k])))
    x = dict(p=(low, np.zeros(len(low))), lam=(np.array([float(d["lam"])]), np.zeros(1)))
    rho = float(pr["r"])
    hits = [(s, T) for s in prev if s["form"] == "orig" for T in [t_ball(x, rho, s)] if T is not None]
    assert hits, "the end point is in no segment of the last stage"
    res.append(junction(x, rho, hits[0][0], hits[0][1], f"{END}", say, extra=upper(tail)))
    ok = all(j["ok"] for j in res)
    say(f"all junctions: {'OK' if ok else 'FAILED'}")
    with open(out, "w") as fh:
        json.dump(dict(chain=CHAIN, end=END, junctions=res, ok=ok, log=log,
                       code_sha256=nk.code_record(),
                       inputs={s["name"]: nk.sha256(f"{SEGDIR}/{s['name']}.npz") for _, ss in stages for s in ss},
                       results={**{f"{SEGDIR}/{s['name']}.json": nk.sha256(f"{SEGDIR}/{s['name']}.json")
                                   for _, ss in stages for s in ss},
                                END + ".npz": nk.sha256(END + ".npz"), END + ".json": nk.sha256(END + ".json")}),
                  fh, indent=1)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
