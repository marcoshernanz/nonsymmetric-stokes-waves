"""Computer-assisted proof of a segment of the chain on water of finite depth: the system of nsw/verify_seg.py
with |D| replaced by K_h, the multiplier with the symbol sigma_k = k coth(k h) (nsw/depth.py), at a fixed depth h of
the conformal strip, for all parameters t in [-1, 1] at once.

The argument is that of nsw/verify_seg.py with the following changes.
- The blocks of T(t) use sigma_k (midpoints and radii) instead of |k| (L_block_idx below, as depth.L_block).
- The residual and the lam column use K_h in ball arithmetic.
- The tail (columns h_j, j > N >= M).  With tau_n = sigma_n - n, which decreases in n >= 1, and the multiplier T
  with the symbol tau, K_h(f h_j) = j f h_j +- f' h^_j + T(f h_j) for a trigonometric polynomial f of degree at
  most M < j, where T(f h_j) has modes >= j - M >= 1, so ||T(f h_j)||_Y <= tau_1 ||f||_Y.  Then
      L_p h_j = j (lam - 2p) h_j - (1 + K_h p) h_j -+ p' h^_j + tau_j (lam - p) h_j - T(p h_j),
      D^2F[r, h_j] = -2j r h_j - (K_h r) h_j -+ r' h^_j - tau_j r h_j - T(r h_j),
  and with tau_j / j <= tau_{N+1} / (N + 1),
      eps_p = ||g (lam - 2p) - 1||_Y + (||g (1 + K_h p)||_Y + ||g p'||_Y + tau_{N+1} ||g (lam - p)||_Y
              + tau_1 ||g||_Y ||p||_Y) / (N + 1),
      eps_off = 2 ||g r||_Y + (||g K_h r||_Y + ||g r'||_Y + tau_{N+1} ||g r||_Y + tau_1 ||g||_Y ||r||_Y) / (N + 1),
  with the suprema over t of the norms (Chebyshev coefficients).
- The second derivative: ||K_h f||_Y <= coth(h) ||f||_X gives gamma = 4 coth(h) sup ||g||_Y.
- The checks: lam - 2w > 0, 1 + K_h w > 0 on the surface (with ||K_h (w - wbar)||_inf <= coth(h) r) and the real
  part nu = 1 + sum_k k / sinh(k h) (a_k cos(ku) + b_k sin(ku)) of the derivative of the conformal map on the
  bottom positive (the conditions of the lemma on finite depth), and the asymmetry and the periods as in
  verify_seg.py.

Usage:
  python -m nsw.verify_hseg prepare STAGE h N Mg OUTDIR SPEC h1 h2 ...   (floating point; SPEC as in segment.py,
      the start point of the stage, data/proof/STAGE.npz, is continued through the depths h1, h2, ..., h)
  python -m nsw.verify_hseg prove seg.npz N out.json                     (rigorous)
"""
import json
import sys
import time

import numpy as np
from flint import arb

from . import cheb
from . import depth as dp
from . import mr
from . import nk
from . import opblocks as ob
from .cheb import ChebTrig
from .trig import Trig, lower, upper
from .verify_point import trig_min
from .verify_seg import constants, eval_mr_coeffs, in_cls, mr_add, mr_scale, parse_cls, w_coeffs

U = mr.U


# ------------------------------------------------------------------------------------------------ blocks
def L_block_idx(w, Kw, lam, kr, tr, kc, tc, sig, sigr, wr=None, lamr=0.0):
    """opblocks.L_block_idx with the symbol sig (radii sigr) instead of |k|: an enclosure of the block of
        L = lam K_h - 1 - M_{K_h w} - M_w K_h - K_h M_w
    for every w and lam within the radii wr, lamr of w, lam.  The midpoint entries and the rounding bound are those
    of depth.L_block; the true symbol adds delta |lam| sigr_k + [M_{sigr |w|}]^abs + (sigr_k + sigr_j) [M_{|w|}]^abs,
    the ball of w adds [M_{s wr}]^abs + (s_k + s_j) [M_{wr}]^abs with s = sig + sigr, and the ball of lam adds
    delta lamr s_k."""
    kk = sig[kr][:, None] + sig[kc][None, :]
    rr = sigr[kr][:, None] + sigr[kc][None, :]
    Mw_abs = ob.mult_block_idx(w, kr, tr, kc, tc, absval=True)
    Lm = -ob.mult_block_idx(Kw, kr, tr, kc, tc) - ob.mult_block_idx(w, kr, tr, kc, tc) * kk
    S = ob.mult_block_idx(Kw, kr, tr, kc, tc, absval=True) + Mw_abs * kk
    pos = {(int(k), int(t)): j for j, (k, t) in enumerate(zip(kc, tc))}
    diag = []
    for i, (k, t) in enumerate(zip(kr, tr)):
        j = pos.get((int(k), int(t)))
        if j is not None:
            Lm[i, j] += lam * sig[k] - 1.0
            S[i, j] += abs(lam) * sig[k] + 1.0
            diag.append((i, j, int(k)))
    Lr = (16 * U) * S + mr.ETA
    Lr = Lr + (Mw_abs * rr + ob.mult_block_idx(dp._scaled_abs(w, sigr), kr, tr, kc, tc, absval=True)) * (1 + 8 * U)
    for i, j, k in diag:
        Lr[i, j] = (Lr[i, j] + abs(lam) * sigr[k]) * (1 + 8 * U)
    if wr is not None:
        s = (sig + sigr) * (1 + 2 * U)
        ks = s[kr][:, None] + s[kc][None, :]
        Rw = (ob.mult_block_idx(dp._scaled_abs(wr, s), kr, tr, kc, tc, absval=True)
              + ob.mult_block_idx(wr, kr, tr, kc, tc, absval=True) * ks)
        Lr = Lr + Rw * (1 + 8 * U)
    if lamr:
        for i, j, k in diag:
            Lr[i, j] = (Lr[i, j] + lamr * (sig[k] + sigr[k])) * (1 + 8 * U)
    return Lm, Lr


def W_block_idx(g, w, Kw, lam, rows, cols, inner_of, sig, sigr, gr=None, wr=None, lamr=0.0):
    """opblocks.W_block_idx with the blocks of L above (the same inner modes: L_ij = 0 unless |i - j| <= M or
    i + j <= M, since the symbol is diagonal)."""
    Mg, M = ob.nmodes(g), ob.nmodes(w)
    kr, tr = rows
    kc, tc = cols
    if len(kr) == 0 or len(kc) == 0:
        z = np.zeros((len(kr), len(kc)))
        return z, z + mr.ETA
    ki, ti = inner_of(max(0, int(kr.min()) - Mg, int(kc.min()) - M), int(min(kr.max() + Mg, kc.max() + M)))
    Gm, Gr = ob.mult_block_mr_idx(g, kr, tr, ki, ti, fr=gr)
    Lm, Lr = L_block_idx(w, Kw, lam, ki, ti, kc, tc, sig, sigr, wr=wr, lamr=lamr)
    Cm, Cr = mr.matmul(Gm, Gr, Lm, Lr)
    del Gm, Gr, Lm, Lr
    kw = np.maximum(kr, 1).astype(float)[:, None]
    Wm = Cm / kw
    Wr = (Cr / kw) * (1 + 2 * U) + (1.01 * U) * np.abs(Wm) + mr.ETA
    mr.check_finite(Wm, Wr)
    return Wm, Wr


class Symbol:
    """sigma_k = k coth(k h) as balls (cached) and K_h on Trig and ChebTrig."""

    def __init__(self, h):
        self.h = h
        self.cache = {}

    def __call__(self, k):
        k = abs(int(k))
        if k not in self.cache:
            self.cache[k] = dp.sigma(k, self.h)
        return self.cache[k]

    def trig(self, T):
        return T._mapk(lambda k, c: c * self(k))

    def cheb(self, C):
        return ChebTrig([self.trig(c) for c in C.c])


# ------------------------------------------------------------------------------------------------ data
def prepare(stage, h, N, Mg, outdir, spec, steps):
    """The data of segment.py on the depth h: the floating-point functions of numerics.py are given the symbol
    k coth(k h) (no error control is needed for the data), the start point of the stage is continued from deep
    water through the depths steps, and the segments are prepared from it.  The data files record h."""
    from . import numerics as nm
    from . import segment as sg
    deep = nm.kvec
    cur = [np.inf]

    def kvec_h(n):
        k = deep(n)
        if np.isinf(cur[0]):
            return k
        out = k.copy()
        nz = k > 0
        out[nz] = k[nz] / np.tanh(k[nz] * cur[0])
        return out

    nm.kvec = kvec_h
    try:
        ell, rho, z = sg.start(stage, N)
        D, _ = sg.stage_systems(stage, N, ell, rho)
        for hh in list(steps) + [h]:
            cur[0] = hh
            z, res = D.newton(z, 0.0, rho)
            print(f"start point of {stage} at h = {hh}: residual {res:.1e}, lam {D.split(z)[2]!r}", flush=True)
        sg.prepare_stage(stage, N, Mg, outdir, spec, start_point=(ell, rho, z), extra=dict(h=h))
    finally:
        nm.kvec = deep


# ------------------------------------------------------------------------------------------------ proof
def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    h = float(d["h"])
    assert 0 < h < np.inf
    stage, form = str(d["stage"]), str(d["form"])
    clsP, clsR, phase = parse_cls(str(d["clsP"])), parse_cls(str(d["clsR"])), bool(d["phase"])
    Pc, Rc, Lc, Gc = d["P"], d["R"], d["LAM"], d["G"]
    a0, a1, rho, ellv, dB = float(d["a0"]), float(d["a1"]), float(d["rho"]), d["ell"], int(d["dB"])
    M, Mg = ob.nmodes(Pc[0]), ob.nmodes(Gc[0])
    dx, dg = Pc.shape[0] - 1, Gc.shape[0] - 1
    hasR = len(clsR) > 0
    hasP = len(clsP) > 0
    desing = form == "desing"
    assert N >= M and Mg + 6 <= N and ob.nmodes(ellv) == M
    assert Rc.shape == Pc.shape and Lc.shape == (Pc.shape[0],), "p, r and lam must have the same degree in t"
    assert M >= 30, "the checks read the modes up to 30"
    kM, tM = ob.layout(0, M)
    kg, tg = ob.layout(0, Mg)
    inP_M, inR_M = in_cls(kM, tM, clsP), in_cls(kM, tM, clsR)
    assert not Pc[:, ~inP_M].any() and not Rc[:, ~inR_M].any()
    gcls_ok = in_cls(kg, tg, clsP) | (kg == 0)
    assert not Gc[:, ~gcls_ok].any()
    if not hasP:
        assert not Gc[:, 1:].any(), "g is constant when P is empty"
    ell_cls = inR_M if desing else inP_M
    assert not ellv[~ell_cls].any()
    if phase:
        assert not Pc[:, M + 6].any() and not Rc[:, M + 6].any()
    if desing:
        assert hasR and max(abs(a0), abs(a1)) <= 1.0
    else:
        assert not hasR
    pm, ph = (arb(a0) + arb(a1)) / 2, (arb(a1) - arb(a0)) / 2
    s_co = [pm, ph] if desing else [arb(0)]
    c_co = [arb(rho)] if desing else [pm, ph]
    K = N + M + Mg
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  {stage} {form} [{a0!r}, {a1!r}]  h={h!r}  M={M} Mg={Mg} "
        f"N={N} K={K} dx={dx} dg={dg} dB={dB}")

    # ---------------------------------------------------------------- the symbol
    sig, sigr = dp.sigma_mr(K + M + Mg + 1, h)
    coth = dp.coth_upper(h)
    tau1, tauN = dp.tau_upper(1, h), dp.tau_upper(N + 1, h)
    Ks = Symbol(h)
    say(f"coth(h) <= {coth:.6f}  tau_1 <= {tau1:.3e}  tau_(N+1) <= {tauN:.3e}  max radius of sigma {sigr.max():.1e}")

    # ---------------------------------------------------------------- unknowns and weights
    kF, tF = ob.layout(0, N)
    mP, mR = in_cls(kF, tF, clsP), in_cls(kF, tF, clsR)
    nP, nR = int(mP.sum()), int(mR.sum())
    posF = -np.ones(len(kF), dtype=int)
    posF[mP] = np.arange(nP)
    posF[mR] = nP + np.arange(nR)
    n = nP + nR + 1 + int(phase)
    kwF = ob.kweight((0, N))
    wF = np.ones(n)
    wF[posF[posF >= 0]] = kwF[posF >= 0]
    iL = nP + nR

    def S_range(lo, hi):
        k, t = ob.layout(lo, hi)
        keep = in_cls(k, t, clsP) | in_cls(k, t, clsR)
        return k[keep], t[keep]

    colsF_ord = np.argsort(np.where(posF >= 0, posF, n))[:nP + nR]
    unknowns = (kF[colsF_ord], tF[colsF_ord])
    assert (posF[colsF_ord] == np.arange(nP + nR)).all()

    # ---------------------------------------------------------------- residual, eps, gamma (coefficients)
    Pt, Rt, Gt = ChebTrig.from_arrays(Pc), ChebTrig.from_arrays(Rc), ChebTrig.from_arrays(Gc)
    Lt = ChebTrig.scalar(Lc)
    St = ChebTrig.scalar(s_co)
    DP, DR = Ks.cheb(Pt), Ks.cheb(Rt)
    A = DP * Lt - Pt - Pt * DP - Ks.cheb(Pt * Pt) * arb(0.5)
    if hasR:
        Q = Rt * DR * arb(-2) - Ks.cheb(Rt * Rt)
        keepP = lambda k, t: bool(in_cls(np.array(k), np.array(t), clsP))  # noqa: E731
        keepR = lambda k, t: bool(in_cls(np.array(k), np.array(t), clsR))  # noqa: E731
        A = A + (St * St * arb(0.5)) * Q.project(keepP)
        Bq = DR * Lt - Rt - Rt * DP - Pt * DR - Ks.cheb(Pt * Rt) + (St * arb(0.5)) * Q.project(keepR)
    gA = Gt * A
    gB = Gt * Bq if hasR else None
    degv = max(gA.deg, gB.deg if hasR else 0, dx, 1)
    VFm = np.zeros((degv + 1, n))
    VFr = np.zeros((degv + 1, n))
    nvT = arb(0)
    for k in range(degv + 1):
        if k <= gA.deg:
            am, ar = gA.c[k].to_mr(N)
            nvT += arb(gA.c[k].norm("Y", kmin=N + 1))
        else:
            am, ar = np.zeros(len(kF)), np.zeros(len(kF))
        if hasR and k <= gB.deg:
            bm, br = gB.c[k].to_mr(N)
            nvT += arb(gB.c[k].norm("Y", kmin=N + 1))
        else:
            bm, br = np.zeros(len(kF)), np.zeros(len(kF))
        vm, vr = np.where(mR, bm, am), np.where(mR, br, ar)
        vm, vr = vm / kwF, (vr / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(vm / kwF) + mr.ETA
        VFm[k, posF[posF >= 0]] = vm[posF >= 0]
        VFr[k, posF[posF >= 0]] = vr[posF >= 0]
    for k in range(degv + 1):
        e = arb(0)
        if k <= dx:
            for i in np.nonzero(ellv)[0]:
                e += arb(float(ellv[i])) * arb(float(Pc[k, i] + Rc[k, i]))
        if k < len(c_co):
            e -= c_co[k]
        VFm[k, iL], VFr[k, iL] = cheb.ball_to_mr(e)
    nvT = upper(nvT)
    nA = A.sup_norm("Y")
    nB_ = Bq.sup_norm("Y") if hasR else 0.0
    ng = Gt.sup_norm("Y")
    eps_g = (Gt * (Lt - Pt * arb(2)) - 1).sup_norm("Y")
    nP2 = (Gt * (DP + 1)).sup_norm("Y")
    nP3 = (Gt * Pt.deriv()).sup_norm("Y")
    nP4 = (Gt * (Lt - Pt)).sup_norm("Y")
    npY = Pt.sup_norm("Y")
    eps_p = arb(eps_g) + (arb(nP2) + arb(nP3) + arb(tauN) * arb(nP4) + arb(tau1) * arb(ng) * arb(npY)) / (N + 1)
    if hasR:
        ngr = (Gt * Rt).sup_norm("Y")
        nQ2 = (Gt * DR).sup_norm("Y")
        nQ3 = (Gt * Rt.deriv()).sup_norm("Y")
        nrY = Rt.sup_norm("Y")
        eps_off = 2 * arb(ngr) + (arb(nQ2) + arb(nQ3) + arb(tauN) * arb(ngr) + arb(tau1) * arb(ng) * arb(nrY)) / (N + 1)
        f = arb(1) if hasP else arb(max(abs(a0), abs(a1)))
    else:
        eps_off, f = arb(0), arb(0)
    eps = upper(eps_p + f * eps_off)
    gamma = upper(4 * arb(coth) * arb(ng))
    say(f"sup ||P-part||_Y <= {nA:.3e}  sup ||R-part||_Y <= {nB_:.3e}  sup ||v_T|| <= {nvT:.3e}  "
        f"eps_g <= {eps_g:.3e}  eps_p <= {upper(eps_p):.4f}  eps_off <= {upper(eps_off):.4f}  eps <= {eps:.4f}  "
        f"sup ||g|| <= {ng:.2f}  (deg v = {degv})")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11 and its blocks at a point t
    kwK = ob.kweight((0, K))

    def inputs(tb, mid_only=False):
        pm_, pr_ = cheb.eval_coeffs(Pc, tb)
        rm_, rr_ = cheb.eval_coeffs(Rc, tb)
        lm_, lr_ = cheb.eval_coeffs(Lc[:, None], tb)
        gm_, gr_ = cheb.eval_coeffs(Gc, tb)
        sb = s_co[0] + (s_co[1] * tb if len(s_co) > 1 else 0)
        sm_, sr_ = cheb.ball_to_mr(arb(sb))
        pr_[~inP_M], rr_[~inR_M], gr_[~gcls_ok] = 0.0, 0.0, 0.0
        if mid_only:
            pr_, rr_, gr_ = None, None, None
            lr_, sr_ = np.zeros(1), 0.0
        wm_, wr_ = mr_scale(sm_, sr_, rm_, rr_ if rr_ is not None else np.zeros_like(rm_))
        wm_, wr_ = mr_add(pm_, pr_ if pr_ is not None else np.zeros_like(pm_), wm_, wr_)
        wr_[~(inP_M | inR_M)] = 0.0
        if mid_only:
            wr_ = None
        return dict(p=(pm_, pr_), r=(rm_, rr_), lam=(float(lm_[0]), float(lr_[0])), g=(gm_, gr_),
                    s=(sm_, sr_), w=(wm_, wr_))

    def make_block(inp):
        pm_, pr_ = inp["p"]
        rm_, rr_ = inp["r"]
        lm_, lr_ = inp["lam"]
        gm_, gr_ = inp["g"]
        sm_, sr_ = inp["s"]
        wm_, wr_ = inp["w"]
        Kp, Kr, Kw = dp.Kw_float(pm_, sig), dp.Kw_float(rm_, sig), dp.Kw_float(wm_, sig)

        def Wp(r_, c_):
            return W_block_idx(gm_, pm_, Kp, lm_, r_, c_, S_range, sig, sigr, gr=gr_, wr=pr_, lamr=lr_)

        def Om(r_, c_):
            return W_block_idx(gm_, rm_, Kr, 0.0, r_, c_, S_range, sig, sigr, gr=gr_, wr=rr_)

        def Xw(r_, c_):
            return W_block_idx(gm_, wm_, Kw, lm_, r_, c_, S_range, sig, sigr, gr=gr_, wr=wr_, lamr=lr_)

        def sXw(r_, c_):
            return mr_scale(sm_, sr_, *Xw(r_, c_))

        def block(rows, cols):
            if not hasR:
                return Wp(rows, cols)
            kr, tr = rows
            kc, tc = cols
            rowR, colR = in_cls(kr, tr, clsR), in_cls(kc, tc, clsR)
            Wm = np.zeros((len(kr), len(kc)))
            Wr = np.zeros((len(kr), len(kc)))
            for rm, cm, fn in ((~rowR, ~colR, Wp), (rowR, ~colR, Om), (rowR, colR, Xw), (~rowR, colR, sXw)):
                if rm.any() and cm.any():
                    Xm_, Xr_ = fn((kr[rm], tr[rm]), (kc[cm], tc[cm]))
                    Wm[np.ix_(rm, cm)] = Xm_
                    Wr[np.ix_(rm, cm)] = Xr_
            return Wm, Wr

        # lam column: Lambda^{-1} g K_h (p + r), all modes <= K
        G = Trig.from_real(gm_, gr_)
        Pt_ = Trig.from_real(pm_, pr_)
        Rt_ = Trig.from_real(rm_, rr_)
        lm2, lr2 = (G * (Ks.trig(Pt_) + Ks.trig(Rt_))).to_mr(K)
        lm2, lr2 = lm2 / kwK, (lr2 / kwK) * (1 + 2 * U) + 1.01 * U * np.abs(lm2 / kwK) + mr.ETA

        def lam_col(rows):
            kr, tr = rows
            i = np.where(tr == 0, kr, K + kr)
            return lm2[i], lr2[i]

        return block, lam_col

    def assemble(inp):
        block, lam_col = make_block(inp)
        gm_, gr_ = inp["g"]
        T11m = np.zeros((n, n))
        T11r = np.zeros((n, n))
        for lo, hi in nk.chunks(0, N, chunk):
            rows = S_range(lo, hi)
            Wm, Wr = block(rows, unknowns)
            rpos = posF[np.where(rows[1] == 0, rows[0], N + rows[0])]
            T11m[rpos, :nP + nR] = Wm
            T11r[rpos, :nP + nR] = Wr
            cm, cr = lam_col(rows)
            T11m[rpos, iL] = cm
            T11r[rpos, iL] = cr
        for i in np.where(mR if desing else mP)[0]:
            k, t = int(kF[i]), int(tF[i])
            if k <= M:
                T11m[iL, posF[i]] = ellv[k if t == 0 else M + k]
        if phase:
            Pm, Pr = ob.mult_block_mr(gm_, (0, N), (6, 6), fr=gr_)
            colm = Pm[:, 1] / kwF
            colr = (Pr[:, 1] / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(colm) + mr.ETA
            sel = posF >= 0
            T11m[posF[sel], iL + 1] = colm[sel]
            T11r[posF[sel], iL + 1] = colr[sel]
            T11m[iL + 1, posF[N + 6]] = 1.0
        return T11m, T11r, block, lam_col

    extra = 1 + int(phase)

    def t21_blocks(block, lam_col):
        for lo, hi in nk.chunks(N + 1, K, chunk):
            rows = S_range(lo, hi)
            Wm, Wr = block(rows, unknowns)
            cm, cr = lam_col(rows)
            z0 = np.zeros((len(rows[0]), extra - 1))
            yield (np.hstack([Wm, cm[:, None], z0]), np.hstack([Wr, cr[:, None], z0]),
                   np.maximum(rows[0], 1).astype(float))

    def t12_blocks(block):
        for lo, hi in nk.chunks(N + 1, K, chunk):
            cols = S_range(lo, hi)
            Wm, Wr = block(unknowns, cols)
            z0 = np.zeros((extra, len(cols[0])))
            yield np.vstack([Wm, z0]), np.vstack([Wr, z0]), np.maximum(cols[0], 1).astype(float)

    # ---------------------------------------------------------------- B_m at dB + 1 points
    taus = cheb.nodes(dB + 1)
    Bs, nBm = [], []
    for m, tau in enumerate(taus):
        T11m, _, _, _ = assemble(inputs(tau, mid_only=True))
        Bm_ = np.linalg.inv(T11m)
        del T11m
        Bs.append(Bm_)
        nBm.append(float(mr.col_norms(Bm_, None, wF, wF).max()))
    nBmax = max(nBm)
    say(f"{dB + 1} inverses: max ||B_m|| <= {nBmax:.4e}")

    def B_at(tb):
        ls = cheb.lagrange(taus, tb)
        Bmid = np.zeros_like(Bs[0])
        sabs, srad = 0.0, 0.0
        for lb, Bm_ in zip(ls, Bs):
            lm_, lr_ = cheb.ball_to_mr(lb)
            Bmid += lm_ * Bm_
            sabs += abs(lm_)
            srad += lr_
        beta = (mr.gamma(dB + 3) * sabs + srad) * nBmax * (1 + 1e-12) + mr.ETA
        return Bmid, beta, ls

    # ---------------------------------------------------------------- operator bounds at nM points
    from .verify_dseg import eye_minus_norm
    degT11 = dg + dx + (2 if (desing and hasR) else 0)
    nM = dB + degT11 + 1
    tj = cheb.nodes(nM)
    rec = dict(z=[], z2=[], nB=[], nT21=[], e21B=[], e12B=[])
    for j, tb in enumerate(tj):
        inp = inputs(tb)
        T11m, T11r, block, lam_col = assemble(inp)
        Bmid, beta, _ = B_at(tb)
        nT11 = float(mr.col_norms(T11m, T11r, wF, wF).max())
        z = (eye_minus_norm(Bmid, None, T11m, T11r, wF) + beta * nT11) * (1 + 1e-12)
        z2 = (eye_minus_norm(T11m, T11r, Bmid, None, wF) + beta * nT11) * (1 + 1e-12)
        del T11m, T11r
        nB = (float(mr.col_norms(Bmid, None, wF, wF).max()) + beta) * (1 + 1e-12)
        acc_T21B, acc_T21 = np.zeros(n), np.zeros(n)
        nbl = 0
        for Wm, Wr, wr in t21_blocks(block, lam_col):
            acc_T21 += nk.wsum_cols(Wm, Wr, wr)
            Pm, Pr = mr.matmul(Wm, Wr, Bmid, None)
            acc_T21B += nk.wsum_cols(Pm, Pr, wr)
            nbl += 1
            del Wm, Wr, Pm, Pr
        fsum = 1 + 4 * (nbl + 4) * U
        nT21 = float((acc_T21 / wF).max()) * fsum * (1 + 2 * U)
        e21B = (float((acc_T21B / wF).max()) * fsum * (1 + 2 * U) + nT21 * beta) * (1 + 1e-12)
        e12B, nT12 = 0.0, 0.0
        for Wm, Wr, wc in t12_blocks(block):
            nT12 = max(nT12, float(mr.col_norms(Wm, Wr, wF, wc).max()))
            Pm, Pr = mr.matmul(Bmid, None, Wm, Wr)
            e12B = max(e12B, float(mr.col_norms(Pm, Pr, wF, wc).max()))
            del Wm, Wr, Pm, Pr
        e12B = (e12B + beta * nT12) * (1 + 1e-12)
        del Bmid
        for key, val in (("z", z), ("z2", z2), ("nB", nB), ("nT21", nT21), ("e21B", e21B), ("e12B", e12B)):
            rec[key].append(val)
        say(f"point {j + 1}/{nM}: z <= {z:.3e}  z' <= {z2:.3e}  ||B|| <= {nB:.4e}  ||T21|| <= {nT21:.3e}  "
            f"||T21 B|| <= {e21B:.4f}  ||B T12|| <= {e12B:.4f}  (beta {beta:.1e})")
    fac = dict(z=cheb.lebesgue(nM), z2=cheb.lebesgue(nM), e21B=cheb.lebesgue(nM), e12B=cheb.lebesgue(nM),
               nT21=cheb.uniform_factor(degT11, nM), nB=cheb.uniform_factor(dB, nM))
    sup = {key: upper(arb(fac[key]) * arb(max(v))) for key, v in rec.items()}
    sup["nB"] = min(sup["nB"], upper(arb(cheb.lebesgue(dB + 1)) * arb(nBmax)))
    say(f"factors: Lebesgue {fac['z']:.3f} with {nM} points, {fac['nT21']:.3f} for T21 (degree {degT11}), "
        f"{fac['nB']:.3f} for B (degree {dB})")
    say(f"uniform: z <= {sup['z']:.3e}  z' <= {sup['z2']:.3e}  ||B|| <= {sup['nB']:.4e}  "
        f"||T21|| <= {sup['nT21']:.3e}  ||T21 B|| <= {sup['e21B']:.4f}  ||B T12|| <= {sup['e12B']:.4f}")
    if not sup["z"] < 1:
        raise ArithmeticError("sup ||I - B T11|| is not < 1")

    # ---------------------------------------------------------------- ||B v_F|| at nV points
    nV = 3 * (dB + degv)
    nBv = []
    for tb in cheb.nodes(nV):
        vm, vr = eval_mr_coeffs(VFm, VFr, tb)
        ls = cheb.lagrange(taus, tb)
        ym, yr = np.zeros(n), np.zeros(n)
        for lb, Bm_ in zip(ls, Bs):
            lm_, lr_ = cheb.ball_to_mr(lb)
            Pm, Pr = mr.matmul(Bm_, None, vm[:, None], vr[:, None])
            sm2, sr2 = mr_scale(lm_, lr_, Pm[:, 0], Pr[:, 0])
            ym, yr = mr_add(ym, yr, sm2, sr2)
        nBv.append(float(mr.col_norms(ym[:, None], yr[:, None], wF, np.ones(1))[0]))
    LV = cheb.uniform_factor(dB + degv, nV)
    supBv = upper(arb(LV) * arb(max(nBv)))
    say(f"sup ||B v_F|| <= {supBv:.3e} (factor {LV:.3f} with {nV} points)")
    Bs.clear()

    res = dict(input=path, input_sha256=nk.sha256(path), stage=stage, form=form, a0=a0, a1=a1,
               rho=rho, depth=h, M=M, Mg=Mg, N=N, K=K, dx=dx, dg=dg, dB=dB, nM=nM, nV=nV, kernel=mr.kernel_id(),
               coth=coth, tau_1=tau1, tau_N1=tauN, eps_g=eps_g, eps_p=upper(eps_p), eps_off=upper(eps_off), eps=eps,
               norm_g=ng, norm_vT=nvT, nodes=rec, max_norm_Bm=nBmax)
    res.update(constants(sup["z"], sup["nB"], sup["nT21"], sup["e21B"], sup["e12B"], eps, supBv, nvT, gamma, say,
                         z2=sup["z2"]))
    if res["proved"]:
        res.update(checks(stage, form, Pc, Rc, Lc, s_co, M, res["r"], h, coth, Ks, say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(stage, form, Pc, Rc, Lc, s_co, M, r, h, coth, Ks, say):
    """The conditions of the lemma on finite depth, the asymmetry and the periods for all t, for the solutions
    w(t) = p(t) + s(t) r(t) (desing) or p(t) (orig) with ||w(t) - wbar(t)||_X + |lam(t) - lambar(t)| <= r."""
    out = {}
    rb = arb(r)
    desing = form == "desing"
    Pt, Rt = ChebTrig.from_arrays(Pc), ChebTrig.from_arrays(Rc)
    Wt = Pt + ChebTrig.scalar(s_co) * Rt if desing else Pt
    Lt = ChebTrig.scalar(Lc)
    q = Lt - Wt * arb(2)
    gq = Ks.cheb(Wt) + 1
    dq = upper(sum((arb(k * k) * arb(c.norm("Y")) for k, c in enumerate(q.c)), arb(0)))
    dgq = upper(sum((arb(k * k) * arb(c.norm("Y")) for k, c in enumerate(gq.c)), arb(0)))
    npc = 32
    centers = (np.arange(npc) + 0.5) / npc * 2 - 1
    mq, mg = np.inf, np.inf
    for tc in centers:
        T = cheb.T_values(arb(float(tc)), len(q.c) - 1)
        qc = sum((c * x for c, x in zip(q.c, T)), Trig.constant(arb(0)))
        gc = sum((c * x for c, x in zip(gq.c, T)), Trig.constant(arb(0)))
        mq = min(mq, trig_min(qc, 2 ** 17))
        mg = min(mg, trig_min(gc, 2 ** 17))
    mq = lower(arb(mq) - arb(dq) / npc)
    mg = lower(arb(mg) - arb(dgq) / npc)
    out["min_lam_minus_2w_lower"] = mq
    out["min_1_plus_Kw_lower"] = mg
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(arb(mg) > arb(coth) * rb * (1 + 1e-12))

    def wco(idx):
        return w_coeffs(Pc, Rc, s_co, idx) if desing else [arb(float(x)) for x in Pc[:, idx]]

    # the bottom: nu >= 1 - sum_k k (|a_k| + |b_k|) / sinh(k h) - r / sinh(h), with |a_k(wbar(t))| bounded by the
    # sum of the absolute values of its Chebyshev coefficients
    hb = arb(h)
    sb = arb(0)
    for k in range(1, M + 1):
        ak = sum((abs(c) for c in wco(k) + wco(M + k)), arb(0))
        if ak == 0:
            continue
        sb += arb(k) * ak / (arb(k) * hb).sinh()
    bottom = 1 - sb - rb / hb.sinh()
    out["min_bottom_lower"] = lower(bottom)
    out["bottom"] = bool(bottom > 0)
    say(f"for all t: min(lam - 2 wbar) >= {mq:.4e}, min(1 + K_h wbar) >= {mg:.4e}, bottom >= "
        f"{out['min_bottom_lower']:.4f}  (regular: {out['regular']}, graph: {out['graph']}, bottom: {out['bottom']})")

    def coef_lower(idx, k):
        return lower(arb(cheb.poly_lower_abs(wco(idx))) - rb / k)

    if stage == "p6b":
        a6 = coef_lower(6, 6)
        out["a6_lower"] = a6
        out["beta_zero"] = bool(a6 > 0)
        pi = arb.pi()
        worst = np.inf
        detail = []
        for m in range(12):
            if desing and m in (0, 6):
                detail.append((m, "sine part s r != 0"))
                continue
            u0 = pi * m / 6
            best, bestk = -np.inf, None
            for k in range(1, 31):
                ak, bk = wco(k), wco(M + k)
                sk, ck = (k * u0).sin(), (k * u0).cos()
                n_ = max(len(ak), len(bk))
                ak += [arb(0)] * (n_ - len(ak))
                bk += [arb(0)] * (n_ - len(bk))
                im = [(a * sk - b * ck) / 2 for a, b in zip(ak, bk)]
                mg_ = lower(arb(cheb.poly_lower_abs(im, pieces=16)) - rb / (2 * k))
                if mg_ > best:
                    best, bestk = mg_, k
                if best > 1e-7:
                    break
            worst = min(worst, best)
            detail.append((m, bestk, best))
        out["asymmetry_margin"] = worst
        out["asymmetry_detail"] = detail
        nonsym = bool(worst > 0)
        out["nonsymmetric_for_s_nonzero" if desing else "nonsymmetric"] = nonsym
        say(f"a_6 bounded away from 0 by {a6:.3e} (beta = 0: {out['beta_zero']}); asymmetry margin {worst:.3e} "
            f"(non-symmetric{' for s != 0' if desing else ''}: {nonsym})")
    nz = [k for k in range(1, 13) if max(coef_lower(k, k), coef_lower(M + k, k)) > 0]
    out["nonzero_modes_le_12"] = nz
    say(f"modes k <= 12 with a coefficient bounded away from zero for all t: {nz}")
    if desing:
        nzr = []
        for k in range(1, 13):
            lo = lower(arb(cheb.poly_lower_abs([arb(float(x)) for x in Rc[:, k]])) - rb / k)
            lo2 = lower(arb(cheb.poly_lower_abs([arb(float(x)) for x in Rc[:, M + k]])) - rb / k)
            if max(lo, lo2) > 0:
                nzr.append(k)
        out["nonzero_modes_of_r_le_12"] = nzr
        say(f"modes k <= 12 with a coefficient of r bounded away from zero for all t: {nzr}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                json.loads(sys.argv[7]), [float(v) for v in sys.argv[8:]])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
