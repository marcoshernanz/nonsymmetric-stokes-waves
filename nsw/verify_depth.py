"""Computer-assisted proof of a non-symmetric wave on water of finite depth (the conformal depth h).

The same argument as nsw/verify_point.py for the system

    G(w, beta) = ( F_h(w, lam) + beta sin(6u),  b_6(w) ),   F_h(w, lam) = lam K_h w - w - w K_h w - K_h(w^2)/2,

at fixed lam, where K_h is the multiplier with the symbol sigma_k = k coth(k h) (nsw/depth.py).  The changes:
- the blocks of T = A0 DG(zbar) use sigma_k (with radii) instead of |k|;
- the tail bound: for j > N >= M, with tau_n = sigma_n - n (decreasing in n),
    L h_j = j (lam - 2w) h_j - (1 + K_h w) h_j -+ w' h^_j + tau_j (lam - w) h_j - T(w h_j),
  where T has the symbol tau and T(w h_j) has modes >= j - M >= 1, so that
    eps = ||g (lam - 2w) - 1||_Y + (||g (1 + K_h w)||_Y + ||g w'||_Y + tau_{N+1} ||g (lam - w)||_Y
          + tau_1 ||g||_Y ||w||_Y) / (N + 1);
- ||K_h f||_Y <= coth(h) ||f||_X gives gamma = 4 coth(h) ||g||_Y.
The checks for the zero (w, beta) with ||w - wbar||_X + |beta| <= r: beta = 0, the asymmetry and the period (as
for deep water), lam - 2w > 0, 1 + K_h w > 0 on the surface, and the real part of the derivative of the conformal
map on the bottom, 1 + sum_k k / sinh(k h) (a_k cos(ku) + b_k sin(ku)), positive; the depth h - a_0(w) of the fluid
and the speed c, c^2 = (lam - 2w)((1 + K_h w)^2 + w'^2) at u = 0, are enclosed.

Usage:
  python -m nsw.verify_depth prepare start.npz h M Mg out.npz h1 h2 ...  (floating point, continuation in h)
  python -m nsw.verify_depth prove point.npz N out.json                 (rigorous)
"""
import json
import sys
import time

import numpy as np
from flint import acb, arb

from . import depth as dp
from . import mr
from . import nk
from . import numerics as nm
from . import opblocks as ob
from .trig import Trig, lower, upper
from .verify_point import trig_min

U = mr.U


def prepare(start, h, M, Mg, out, steps):
    """Newton's method at the speed parameter of start.npz (a deep-water wave), continued through the depths
    steps (decreasing, ending with h), with M modes, and g = 1 / (lam - 2w) with Mg modes."""
    d = np.load(start)
    x, lam = nm.pad(d["x"].astype(float), M), float(d["lam"])
    for hh in list(steps) + [h]:
        x, beta, res = dp.newton(x, lam, hh)
        print(f"h = {hh}: residual {res:.1e}, beta {beta:.1e}, a_0 {x[0]:+.6e}")
    x[M + 6] = 0.0
    wg = nm.to_grid(x, nm.grid_size(max(M, Mg) * 4))
    g = nm.from_grid(1.0 / (lam - 2 * wg), Mg)
    B = dp.bernoulli(x, lam, h)
    np.savez(out, x=x, lam=lam, g=g, h=h)
    print(f"prepared {out}: h={h} M={M} Mg={Mg} lam={lam!r} residual {res:.1e}; c^2 = {B.mean():.12f} on the grid "
          f"with relative spread {(B.max() - B.min()) / B.mean():.1e}")


def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    x, lam, g, h = d["x"], float(d["lam"]), d["g"], float(d["h"])
    M, Mg = ob.nmodes(x), ob.nmodes(g)
    K = N + M + Mg
    assert N >= M, "the tail bound needs N >= M"
    assert x[M + 6] == 0.0
    assert Mg + 6 <= N, "g sin(6u) must have no modes in the tail"
    assert 0 < h < np.inf and M >= 60
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  h={h!r} M={M} Mg={Mg} N={N} K={K} lam={lam!r}")
    sig, sigr = dp.sigma_mr(K + M + Mg + 1, h)
    coth = dp.coth_upper(h)
    tau1, tauN = dp.tau_upper(1, h), dp.tau_upper(N + 1, h)
    say(f"coth(h) <= {coth:.6f}  tau_1 <= {tau1:.3e}  tau_(N+1) <= {tauN:.3e}  max radius of sigma {sigr.max():.1e}")

    # ---------------------------------------------------------------- ball arithmetic
    W = Trig.from_real(x)
    KW = dp.ksym(W, h)
    Gt = Trig.from_real(g)
    lamb = arb(lam)
    Fw = KW * lamb - W - W * KW - dp.ksym(W * W, h) * arb(0.5)
    gF = Gt * Fw
    vF_m, vF_r = gF.to_mr(N)
    kwF = ob.kweight((0, N))
    vF_m, vF_r = vF_m / kwF, (vF_r / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(vF_m / kwF) + mr.ETA
    vF_m = np.concatenate([vF_m, [0.0]])        # the component b_6(wbar) = 0 exactly
    vF_r = np.concatenate([vF_r, [0.0]])
    nvT = gF.norm("Y", kmin=N + 1)
    eps_g = (Gt * (W * (-2) + lamb) - 1).norm("Y")
    nP2 = (Gt * (KW + 1)).norm("Y")
    nP3 = (Gt * W.deriv()).norm("Y")
    nP4 = (Gt * (lamb - W)).norm("Y")
    ng = Gt.norm("Y")
    nw = W.norm("Y")
    nres = Fw.norm("Y")
    A = lambda v: arb(float(v))  # noqa: E731
    eps = upper(A(eps_g) + (A(nP2) + A(nP3) + A(tauN) * A(nP4) + A(tau1) * A(ng) * A(nw)) / (N + 1))
    say(f"||F_h(wbar)||_Y <= {nres:.3e}  ||v_T|| <= {nvT:.3e}  eps_g <= {eps_g:.3e}  ||P2|| <= {nP2:.2f}  "
        f"||P3|| <= {nP3:.2f}  eps <= {eps:.4f}  ||g|| <= {ng:.2f}")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11
    Kw = dp.Kw_float(x, sig)
    n = 2 * N + 2
    T11m = np.zeros((n, n))
    T11r = np.zeros((n, n))
    for rows in nk.chunks(0, N, chunk):
        Wm, Wr = dp.W_block(g, x, Kw, lam, rows, (0, N), sig, sigr)
        idx = nk.index_in(rows, (0, N))
        T11m[idx, :n - 1] = Wm
        T11r[idx, :n - 1] = Wr
    Pm, Pr = ob.mult_block_mr(g, (0, N), (6, 6))   # columns cos 6, sin 6
    T11m[:n - 1, n - 1] = Pm[:, 1] / kwF
    T11r[:n - 1, n - 1] = (Pr[:, 1] / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(T11m[:n - 1, n - 1]) + mr.ETA
    T11m[n - 1, N + 6] = 1.0                      # the row of b_6
    wF = np.concatenate([kwF, [1.0]])
    say("T11 assembled")

    def t21_blocks():
        for rows in nk.chunks(N + 1, K, chunk):
            Wm, Wr = dp.W_block(g, x, Kw, lam, rows, (0, N), sig, sigr)
            Wm = np.hstack([Wm, np.zeros((Wm.shape[0], 1))])
            Wr = np.hstack([Wr, np.zeros((Wr.shape[0], 1))])
            yield Wm, Wr, ob.kweight(rows)

    def t12_blocks():
        for cols in nk.chunks(N + 1, K, chunk):
            Wm, Wr = dp.W_block(g, x, Kw, lam, (0, N), cols, sig, sigr)
            Wm = np.vstack([Wm, np.zeros((1, Wm.shape[1]))])
            Wr = np.vstack([Wr, np.zeros((1, Wr.shape[1]))])
            yield Wm, Wr, ob.kweight(cols)

    ng_eff = upper(A(ng) * A(coth))              # gamma = 4 coth(h) ||g||_Y
    bounds = nk.block_bounds(T11m, T11r, wF, vF_m, vF_r, t21_blocks(), t12_blocks(), nvT, eps, ng_eff, say)
    del T11m, T11r
    res = dict(input=path, input_sha256=nk.sha256(path), h=h, M=M, Mg=Mg, N=N, K=K, lam=lam,
               kernel=mr.kernel_id(), coth_h=coth, tau_1=tau1, tau_N1=tauN, eps_g=eps_g, normP2=nP2, normP3=nP3,
               normP4=nP4, eps=eps, norm_g=ng, norm_w=nw, norm_residual=nres, norm_vT=nvT)
    res.update(bounds)
    if res["proved"]:
        res.update(checks(x, lam, h, res["r"], coth, say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(x, lam, h, r, coth, say):
    """Consequences for the zero (w, beta) with ||w - wbar||_X + |beta| <= r."""
    M = ob.nmodes(x)
    out = {}
    rb = arb(r)
    # beta = 0: <F_h(w), w'> = 0 (K_h is symmetric and commutes with d/du), and |a_6(w) - a_6(wbar)| <= r/6.
    out["a6"] = float(x[6])
    out["beta_zero"] = bool(arb(abs(x[6])) > rb / 6)
    # Non-symmetry, as in verify_point.checks.
    pi = arb.pi()
    worst = None
    for m in range(12):
        u0 = pi * m / 6
        best = arb(0)
        for k in range(1, 61):
            ck = acb(arb(float(x[k])) / 2, -arb(float(x[M + k])) / 2)
            im = (ck * (acb(0, k * u0)).exp()).imag
            margin = abs(im) - rb / (2 * k)
            if margin > best:
                best = margin
        lo = lower(best)
        worst = lo if worst is None else min(worst, lo)
    out["asymmetry_margin"] = worst
    out["nonsymmetric"] = bool(worst > 0)
    say(f"a_6 = {x[6]:.4e} (beta = 0: {out['beta_zero']}); min over the 12 centers of the asymmetry margin "
        f"{worst:.3e} (non-symmetric: {out['nonsymmetric']})")
    c1 = acb(arb(float(x[1])) / 2, -arb(float(x[M + 1])) / 2)
    out["c1_abs_lower"] = lower(abs(c1))
    out["period_2pi"] = bool(abs(c1) > rb / 2)
    say(f"|c_1(wbar)| >= {out['c1_abs_lower']:.4e} (minimal period 2 pi: {out['period_2pi']})")
    # lam - 2w > 0 and 1 + K_h w > 0 on the surface; ||K_h (w - wbar)||_inf <= coth(h) r
    W = Trig.from_real(x)
    q = W * (-2) + arb(lam)
    p = dp.ksym(W, h) + 1
    mq = trig_min(q, 2 ** 17)
    mp = trig_min(p, 2 ** 17)
    out["min_lam_minus_2w_lower"] = mq
    out["min_1_plus_Kw_lower"] = mp
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(arb(mp) > arb(coth) * rb * (1 + 1e-12))
    # the bottom: 1 + sum_k k / sinh(k h) (a_k cos + b_k sin) >= 1 - sum_k k (|a_k| + |b_k|) / sinh(k h) - r / sinh(h)
    s = arb(0)
    for k in range(1, M + 1):
        ak, bk = abs(float(x[k])), abs(float(x[M + k]))
        if ak or bk:
            s += arb(k) * (arb(ak) + arb(bk)) / (arb(k) * arb(h)).sinh()
    bottom = 1 - s - rb / arb(h).sinh()
    out["min_bottom_lower"] = lower(bottom)
    out["bottom"] = bool(bottom > 0)
    say(f"min(lam - 2 wbar) >= {mq:.4e}, min(1 + K_h wbar) >= {mp:.4e}, bottom >= {out['min_bottom_lower']:.4f}  "
        f"(regular: {out['regular']}, graph: {out['graph']}, bottom: {out['bottom']})")
    # the depth h - a_0(w) of the fluid and the speed c at u = 0
    dep = arb(h) - arb(float(x[0])) + arb(0, r)
    w0 = arb(float(x[0])) + sum((arb(float(x[k])) for k in range(1, M + 1)), arb(0)) + arb(0, r)
    Kw0 = sum((dp.sigma(k, h) * arb(float(x[k])) for k in range(1, M + 1)), arb(0)) + arb(0, upper(arb(coth) * rb))
    dw0 = sum((arb(k) * arb(float(x[M + k])) for k in range(1, M + 1)), arb(0)) + arb(0, r)
    c2 = (arb(lam) - 2 * w0) * ((1 + Kw0) ** 2 + dw0 ** 2)
    c = c2.sqrt()
    out["depth_lower"], out["depth_upper"] = lower(dep), upper(dep)
    out["c_lower"], out["c_upper"] = lower(c), upper(c)
    out["depth_positive"] = bool(dep > 0)
    say(f"depth of the fluid in [{out['depth_lower']:.10f}, {out['depth_upper']:.10f}], speed c in "
        f"[{out['c_lower']:.12f}, {out['c_upper']:.12f}]")
    return out


if __name__ == "__main__":
    if not sys.argv[1:]:
        print(__doc__)
    elif sys.argv[1] == "prepare":
        prepare(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                [float(v) for v in sys.argv[7:]])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
