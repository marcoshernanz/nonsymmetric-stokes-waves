"""Two further bifurcation points on the curve of Stokes waves with six crests: the period doubling S2 and the
period sextupling S6.

On the Stokes waves p in E_6 near P3 the linearization L_p has a kernel function
  S2  in the sines with k = 3 mod 6 (even about the crests pi/6 + j pi/3, opposite signs at neighboring crests):
      P = E_6, R = sines with k = 3 mod 6, P + R = the functions of period 2 pi/3 that are even about pi/6;
  S6  in the cosines with k = 1, 5 mod 6: P = E_6, R = the cosines with k != 0 mod 6, P + R = E_1.
In both cases P P and P R lie in P and R, and R R in P + R, so the desingularized system of nsw/segment.py (stages
"s2", "s6") applies as for the points of the chain.  The data of one desingularized segment s in [0, 1] at each
point are prepared in floating point, the segment is proved by nsw/verify_seg.py, and the junction of kind (iii)
with the original system of the Stokes waves (data/seg/stokes_*) is checked here as in nsw/verify_chain.py: the zero
of the desingularized system at s = 0 solves the original system of the Stokes stage, and the check places it on the
curve of the theorem of the chain at a parameter t* of a segment, which gives its height and its order with P3.

Usage:
  python -m nsw.verify_sub prepare STAGE c0 N Mg OUTDIR     (floating point; c0 a guess of the speed)
  python -m nsw.verify_sub join OUTDIR out.json             (rigorous)
"""
import json
import sys

import numpy as np

from . import numerics as nm
from . import segment as sg
from .desing import class_indices

SPEC = [{"form": "desing", "a0": 0, "a1": 1, "dx": 6, "dg": 3, "dB": 6}]
KERNEL_CLASS = {"s2": ("sin", 6, (3,)), "s6": ("cos", 6, (1, 5))}
RHO = 1e-5


def stokes(p, lam, N, iters=60):
    """Newton for F(p, lam) = 0 on E_6 at fixed lam."""
    I0 = class_indices(N, ("cos", 6, (0,)))
    p = p.copy()
    for _ in range(iters):
        dp = np.linalg.solve(nm.jacobian(p, lam)[np.ix_(I0, I0)], -nm.F(p, lam)[I0])
        p[I0] += dp
        if np.abs(dp).max() < 1e-15:
            break
    return p


def prepare(stage, c0, N, Mg, outdir):
    d = np.load("data/proof/p3.npz")
    p = stokes(nm.pad(d["p"], N), c0 * c0, N)
    # the kernel vector of the class of the point: the eigenvector of |D|^-1 L_p nearest zero
    K = class_indices(N, KERNEL_CLASS[stage])
    k = np.maximum(nm.kvec(N), 1.0)[K]
    ev, V = np.linalg.eig(nm.jacobian(p, c0 * c0)[np.ix_(K, K)] / k[:, None])
    j = int(np.argmin(np.abs(ev)))
    v = np.zeros(2 * N + 1)
    v[K] = V[:, j].real
    clsP, clsR, phase = sg.STAGES[stage]
    R = sg.indices(N, clsR)
    ell = np.zeros(2 * N + 1)
    ell[R] = v[R] / (v[R] @ v[R])
    r = v * RHO / (ell @ v)
    D, _ = sg.stage_systems(stage, N, ell, RHO)
    z, res = D.newton(D.pack(p, r, c0 * c0), 0.0, RHO, maxit=60)
    p, r, lam, _ = D.split(z)
    others = [(cl, np.abs(r[class_indices(N, ("cos", 6, cl))]).max()) for cl in ((2, 4), (3,))] if stage == "s6" \
        else []
    print(f"{stage}: eigenvalue {ev[j].real:+.3e} at c0 = {c0:.10f}; zero at s = 0: c = {np.sqrt(lam):.12f}, residual "
          f"{res:.1e}, height {sg.height6(N) @ p:.8f}" + "".join(f", max |r| on k = {cl} mod 6: {m:.1e}"
                                                             for cl, m in others), flush=True)
    sg.prepare_stage(stage, N, Mg, outdir, SPEC, start_point=(ell, RHO, z))


def join(outdir, out):
    from flint import arb

    from . import nk
    from . import verify_chain as vc
    from .trig import lower, upper
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    vc.PERIOD_INDEX.update(s2=3, s6=1)              # gcd of the modes of w = p + s r for s != 0
    stokes_segs = [vc.load_seg(s, "stokes") for s in vc.CHAIN[0][1]]
    vc.check_structure([("stokes", stokes_segs)])
    # the Stokes segments join into one curve: the junctions of the chain, checked for these data
    with open(f"{vc.SEGDIR}/chain.json") as fh:
        chain = json.load(fh)
    assert chain["ok"] and chain["chain"][0] == ["stokes", vc.CHAIN[0][1]]
    for s in vc.CHAIN[0][1]:
        assert chain["inputs"][s] == nk.sha256(f"{vc.SEGDIR}/{s}.npz"), f"{s}: not the data of the junctions"
        assert chain["results"][f"{vc.SEGDIR}/{s}.json"] == nk.sha256(f"{vc.SEGDIR}/{s}.json"), \
            f"{s}: not the proof of the junctions"
    nk.current_code(chain["code_sha256"], f"{vc.SEGDIR}/chain.json")
    assert "verify_chain.py" in chain["code_sha256"], "chain.json is not a result of verify_chain.py"
    files = [f"{vc.SEGDIR}/chain.json"] + [f"{vc.SEGDIR}/{s}.{e}" for s in vc.CHAIN[0][1] for e in ("npz", "json")] \
        + [f"{vc.SEGDIR}/p3_00.{e}" for e in ("npz", "json")] \
        + [f"{outdir}/{s}_00.{e}" for s in ("s6", "s2") for e in ("npz", "json")]
    res = dict(points={}, log=log, inputs={f: nk.sha256(f) for f in files},
               code_sha256=nk.code_record())
    segdir = vc.SEGDIR
    for stage, where in (("s6", outdir), ("p3", segdir), ("s2", outdir)):
        vc.SEGDIR = where
        try:
            seg = vc.load_seg(f"{stage}_00", stage)
        finally:
            vc.SEGDIR = segdir
        clsP, clsR, phase = sg.STAGES[stage]
        assert seg["form"] == "desing" and seg["a0"] == 0.0 and seg["a1"] > 0 and seg["rho"] == 1e-5 and not phase
        assert seg["clsP"] == clsP and seg["clsR"] == clsR, f"{stage}: classes"
        mp, mr_ = vc.class_mask(seg["clsP"]), vc.class_mask(seg["clsR"])
        assert np.array_equal(mp, vc.class_mask(stokes_segs[-1]["clsP"])) and not (mp & mr_).any()
        # the zero at s = 0 solves the original system of the Stokes stage (kind (iii) of verify_chain.py)
        N = seg["N"]
        assert len(seg["P"][0]) == len(seg["R"][0]) == 2 * N + 1, f"{stage}: the center has other than N modes"
        if stage == "s6":
            # the proof that r_* lies in the cosines with k = 1, 5 mod 6 uses that ell vanishes outside them
            k = np.arange(2 * N + 1)
            keep = (k <= N) & np.isin(k % 6, (1, 5))
            assert not seg["ell"][~keep].any(), "s6: ell is not supported on the cosines with k = 1, 5 mod 6"
        x, rho = vc.start_of(seg)
        hits = [(s, T) for s in stokes_segs if s["form"] == "orig" for T in [vc.t_ball(x, rho, s)] if T is not None]
        assert hits, f"{stage}: the point is in no segment of the Stokes waves"
        s, T = hits[0]
        j = vc.junction(x, rho, s, T, f"bifurcation point of {stage}", say)
        # the height w(pi/6) - w(0): the truncated height of the segment, a(t*), plus the modes of the zero above N
        # (sum_k |a_k| <= rho / (N + 1) there, since xbar has no modes above N)
        ell6 = s["ell"]
        odd6 = np.arange(6, N + 1, 12)                  # the truncated height: -2 a_6j for all odd j with 6j <= N
        assert len(ell6) == 2 * N + 1 and np.all(ell6[odd6] == -2.0) and np.count_nonzero(ell6) == len(odd6)
        height = vc.param(s, T) + arb(0, upper(2 * arb(rho) / (N + 1)))
        steep = height * 3 / arb.pi()
        lm, lr = x["lam"]
        c = arb(float(lm[0]), upper(arb(float(lr[0])) + arb(seg["r"]))).sqrt()
        j.update(steepness_lo=lower(steep), steepness_hi=upper(steep), c_lo=lower(c), c_hi=upper(c), r=seg["r"],
                 r_unique=seg["ru"], input_sha256=nk.sha256(f"{where}/{stage}_00.npz"))
        say(f"{stage}: steepness (w(pi/6) - w(0)) / (pi/3) in [{lower(steep):.10f}, {upper(steep):.10f}], speed in "
            f"[{lower(c):.12f}, {upper(c):.12f}]")
        if stage == "s2":
            # r_*(pi/6): w(pi/6) - w(pi/2) = 2 s r(s)(pi/6) on the new branch
            rm, rr = vc.center(seg, arb(-1))["r"]
            v = arb(0, seg["r"])                   # sup |r - rbar| <= ||r - rbar||_X <= r
            for i in range(len(rm)):
                k = int(i) if i <= N else int(i) - N
                f = (arb.pi() * k / 6).cos() if i <= N else (arb.pi() * k / 6).sin()
                v += arb(float(rm[i]), float(rr[i])) * f
            j.update(r_crest_lo=lower(v), r_crest_hi=upper(v), r_crest_nonzero=bool(v > 0 or v < 0))
            say(f"s2: r_*(pi/6) in [{lower(v):.6e}, {upper(v):.6e}] (rho = {seg['rho']:.0e})")
        res["points"][stage] = j
    t = {k: (v["target"], v["t_lo"], v["t_hi"]) for k, v in res["points"].items()}
    order = len({v[0] for v in t.values()}) == 1 and t["s6"][2] < t["p3"][1] and t["p3"][2] < t["s2"][1]
    say(f"order on the curve S6 < P3 < S2 (parameter t of {t['p3'][0]}): {order}")
    res["order_s6_p3_s2"] = bool(order)
    res["ok"] = bool(all(v["ok"] for v in res["points"].values()) and order and res["points"]["s2"]["r_crest_nonzero"])
    say(f"all: {'OK' if res['ok'] else 'FAILED'}")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res["ok"]


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    else:
        sys.exit(0 if join(sys.argv[2], sys.argv[3]) else 1)
