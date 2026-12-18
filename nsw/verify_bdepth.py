"""Computer-assisted proof of a bifurcation point of the chain as a curve in the depth: the zero of the
desingularized system of a stage (nsw/segment.py) at s = 0,
    H0(z; mu) = ( F_h(p, lam) (+ beta sin 6u),  DF_h(p, lam) r (+ beta sin 6u),  ell(r) - rho,  (b_6(r)) ),
with the first part restricted to the class P, the second to R, z = (p, r, lam[, beta]) and
||z|| = ||p||_X + ||r||_X + |lam| (+ |beta|), for all mu = exp(-2h) in a segment [mu0, mu1] at once.

The system is that of nsw/verify_hseg.py in the desingularized form at s = 0: the blocks of the columns in R and
the rows in P vanish, those of the rows in R are L_p (columns in R) and D^2F[r, .] (columns in P), those of the rows
and the columns in P are L_p.  The parameter is mu, as in nsw/verify_dseg.py: mu(t) = (mu0 + mu1)/2 +
(mu1 - mu0)/2 t, the centers p(t), r(t), lam(t) and the preconditioner g(t) are Chebyshev polynomials in t, and
the symbol sigma_k = k + tau_k(mu) is replaced in the blocks, the lam column and the residual by its interpolant
k + P_k(t) of degree D, with |tau_k(mu(t)) - P_k(t)| <= e for all k and t (verify_dseg.symbol_poly).  With the
multiplier E with the symbol sigma_k - k - P_k(t), ||E f||_Y <= e ||f||_Y, the true operators differ from those with
the polynomial symbol by
    rows P:  lam E dp - M_{E p} dp - M_p E dp - E M_p dp + dlam E p,
    rows R:  lam E dr - M_{E p} dr - M_p E dr - E M_p dr - (M_{E r} + M_r E + E M_r) dp + dlam E r
for the derivative and by lam E p - p E p - E(p^2)/2 (rows P), lam E r - r E p - p E r - E(p r) (rows R) for H0.
With A = diag(Lambda^{-1} M_g, 1, ...) and ||f g||_Y <= ||f||_Y ||g||_Y, ||f||_Y <= ||f||_X, this gives
    ||A (DH0 - DH0^P)|| <= delta = e sup||g||_Y (sup|lam| + 3 sup||p||_Y + 3 sup||r||_Y),
    ||A (H0 - H0^P)(zbar)|| <= rho_v = e sup||g||_Y (sup|lam| (sup||p||_Y + sup||r||_Y) + 3/2 sup||p||_Y^2
                                                      + 3 sup||p||_Y sup||r||_Y),
and the bounds of the proof for the polynomial symbol are enlarged as in verify_dseg.py: ||I - B T11|| and
||I - T11 B|| by ||B|| delta, ||T21|| by delta, ||T21 B|| and ||B T12|| by ||B|| delta, ||B v_F|| by ||B|| rho_v and
||v_T|| by rho_v.  The tail (eps_p and eps_off of verify_hseg.py with f = 1) and the second derivative
(gamma = 4 coth(h) sup||g||_Y, verify_seg.py with s = 0) use the true symbol with tau_k(mu) <= tau_k(mu1),
coth(h) <= (1 + mu1)/(1 - mu1), ||g (1 + K_h p)||_Y <= ||g (1 + |D| p)||_Y + ||g||_Y tau_1(mu1) ||p||_Y and
||g K_h r||_Y <= ||g |D| r||_Y + ||g||_Y tau_1(mu1) ||r||_Y.  The blocks have degree dg + dx + D in t.

For every t the Newton-Kantorovich argument gives exactly one zero z(t) within r_+ of zbar(t), with
||z(t) - zbar(t)|| <= r, and t -> z(t) is continuous.  The checks are made for p(t) for all t: lam - 2p > 0,
1 + K_h p > 0 and the bottom (the conditions of the lemma on finite depth, as in verify_dseg.py), a_6(p) != 0 at
P6b, and the modes k <= 12 of p and of r with a coefficient bounded away from zero.  The segments are joined to each
other, to the desingularized segment of the stage on deep water at mu = 0 (data/seg) and to that at a fixed depth
(data/hseg) by nsw/verify_bchain.py.

Usage:
  python -m nsw.verify_bdepth prepare STAGE mu0 mu1 N Mg dx dg dB D out.npz   (floating point)
  python -m nsw.verify_bdepth prove seg.npz N out.json                         (rigorous)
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
from .verify_dseg import depth_of, eye_minus_norm, k_poly, sigma_at, symbol_poly, tau_mu
from .verify_hseg import W_block_idx
from .verify_point import trig_min
from .verify_seg import constants, eval_mr_coeffs, in_cls, mr_add, mr_scale, parse_cls

U = mr.U


# ------------------------------------------------------------------------------------------------ data
def prepare(stage, mu0, mu1, N, Mg, dx, dg, dB, D, out):
    """The zero of the desingularized system of the stage at s = 0 (the start point data/proof/STAGE.npz on deep
    water) continued in mu with the symbol k coth(k h) in the floating-point functions of numerics.py, Newton's
    method at the dx + 1 Chebyshev points of [mu0, mu1] and g = 1/(lam - 2p) at dg + 1 points."""
    from . import numerics as nm
    from . import segment as sg
    t0 = time.time()
    deep = nm.kvec
    cur = [0.0]

    def kvec_mu(n):
        k = deep(n)
        if cur[0] == 0:
            return k
        out_ = k.astype(float).copy()
        nz = k > 0
        kk = k[nz].astype(float)
        out_[nz] = kk * (1 + cur[0] ** kk) / (1 - cur[0] ** kk)
        return out_

    nm.kvec = kvec_mu
    try:
        clsP, clsR, phase = sg.STAGES[stage]
        ell, rho, z = sg.start(stage, N)
        S, _ = sg.stage_systems(stage, N, ell, rho)

        def solve(mu, z):
            cur[0] = mu
            return S.newton(z, 0.0, rho)

        # continuation to mu0 in small steps of the depth (coarse steps can jump to another branch)
        hs = [12, 10, 8, 7, 6, 5, 4.5, 4, 3.5, 3, 2.75, 2.5, 2.25, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.15,
              1.1, 1.05, 1.0, 0.95, 0.9]
        for h in hs:
            if np.exp(-2 * h) >= mu0:
                break
            z, res = solve(float(np.exp(-2 * h)), z)
            print(f"h = {h}: residual {res:.1e}, lam {float(S.split(z)[2]):.15f}", flush=True)
        tn = cheb.nodes_float(dx + 1)
        sols = {}
        for t in sorted(tn):                                # increasing mu
            mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
            z, res = solve(mu, z)
            sols[t] = z.copy()
            print(f"t = {t:+.4f} mu = {mu:.6e}: residual {res:.1e}, lam {float(S.split(z)[2]):.15f}", flush=True)
        Zc = cheb.coeffs_from_values([sols[t] for t in tn])
        cur[0] = 0.0
        om = np.concatenate([np.maximum(deep(N), 1)[S.P], np.maximum(deep(N), 1)[S.R], [1.0] * (1 + int(phase))])
        err = 0.0
        for t in np.linspace(-1, 1, 7):
            mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
            tj = min(sols, key=lambda s: abs(s - t))
            zt, _ = solve(mu, sols[tj])
            e = float((np.abs(cheb.eval_float(Zc, t) - zt) * om).sum())
            err = max(err, e)
            print(f"  test t = {t:+.3f}: ||zbar(t) - z|| = {e:.2e}", flush=True)
        cur[0] = 0.0
        G = []
        for t in cheb.nodes_float(dg + 1):
            p, r, lam, beta = S.split(cheb.eval_float(Zc, t))
            G.append(sg.g_of(p, lam, Mg, clsP, N))
        Gc = cheb.coeffs_from_values(G)
        Pc = np.zeros((dx + 1, 2 * N + 1))
        Rc = np.zeros((dx + 1, 2 * N + 1))
        Lc = np.zeros(dx + 1)
        for k in range(dx + 1):
            p, r, lam, beta = S.split(Zc[k])
            Pc[k], Rc[k], Lc[k] = p, r, lam
        if phase:
            Pc[:, N + 6] = 0.0
            Rc[:, N + 6] = 0.0
        np.savez(out, stage=stage, form="desing0", rho=rho, ell=ell, P=Pc, R=Rc, LAM=Lc, G=Gc, dB=int(dB), D=int(D),
                 mu0=float(mu0), mu1=float(mu1), phase=phase, clsP=json.dumps(clsP), clsR=json.dumps(clsR))
        print(f"prepared {out}: {stage} mu in [{mu0!r}, {mu1!r}] N={N} Mg={Mg} dx={dx} dg={dg} dB={dB} D={D}; "
              f"interpolation error {err:.2e} [{time.time() - t0:.0f}s]", flush=True)
    finally:
        nm.kvec = deep


# ------------------------------------------------------------------------------------------------ the proof
def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    assert str(d["form"]) == "desing0"
    stage = str(d["stage"])
    clsP, clsR, phase = parse_cls(str(d["clsP"])), parse_cls(str(d["clsR"])), bool(d["phase"])
    Pc, Rc, Lc, Gc = d["P"], d["R"], d["LAM"], d["G"]
    rho, ellv, dB, D = float(d["rho"]), d["ell"], int(d["dB"]), int(d["D"])
    mu0, mu1 = float(d["mu0"]), float(d["mu1"])
    M, Mg = ob.nmodes(Pc[0]), ob.nmodes(Gc[0])
    dx, dg = Pc.shape[0] - 1, Gc.shape[0] - 1
    assert len(clsP) and len(clsR) and Rc.shape == Pc.shape and Lc.shape == (dx + 1,)
    assert N >= M and Mg + 6 <= N and ob.nmodes(ellv) == M and M >= 12
    assert 0 <= mu0 < mu1 < np.exp(-1.0)
    kM, tM = ob.layout(0, M)
    kg, tg = ob.layout(0, Mg)
    inP_M, inR_M = in_cls(kM, tM, clsP), in_cls(kM, tM, clsR)
    assert not (inP_M & inR_M).any()
    assert not Pc[:, ~inP_M].any() and not Rc[:, ~inR_M].any()
    gcls_ok = in_cls(kg, tg, clsP) | (kg == 0)
    assert not Gc[:, ~gcls_ok].any()
    assert not ellv[~inR_M].any()
    if phase:
        assert not Pc[:, M + 6].any() and not Rc[:, M + 6].any()
    K = N + M + Mg
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  {stage} at s = 0, mu in [{mu0!r}, {mu1!r}]  M={M} Mg={Mg} "
        f"N={N} K={K} dx={dx} dg={dg} dB={dB} D={D}")

    # ---------------------------------------------------------------- the symbol
    Psym, ks, e, errs, e_tail = symbol_poly(mu0, mu1, D)
    m1 = arb(mu1)
    tau1, tauN = upper(tau_mu(1, m1)), upper(tau_mu(N + 1, m1))
    coth = upper((1 + m1) / (1 - m1))
    say(f"symbol: ks = {ks}, max interpolation error {max(errs.values()):.2e}, tail {e_tail:.2e}; e <= {e:.2e}; "
        f"tau_1 <= {tau1:.3e}, tau_(N+1) <= {tauN:.3e}, coth(h) <= {coth:.6f}")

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
    A = lambda v: arb(float(v))  # noqa: E731
    Pt, Rt, Gt = ChebTrig.from_arrays(Pc), ChebTrig.from_arrays(Rc), ChebTrig.from_arrays(Gc)
    Lt = ChebTrig.scalar(Lc)
    KP, KR = k_poly(Pt, Psym, ks), k_poly(Rt, Psym, ks)
    Fp = KP * Lt - Pt - Pt * KP - k_poly(Pt * Pt, Psym, ks) * arb(0.5)
    Lr = KR * Lt - Rt - Rt * KP - Pt * KR - k_poly(Pt * Rt, Psym, ks)
    gA, gB = Gt * Fp, Gt * Lr
    degv = max(gA.deg, gB.deg, dx, 1)
    VFm = np.zeros((degv + 1, n))
    VFr = np.zeros((degv + 1, n))
    nvT = arb(0)
    for k in range(degv + 1):
        if k <= gA.deg:
            am, ar = gA.c[k].to_mr(N)
            nvT += arb(gA.c[k].norm("Y", kmin=N + 1))
        else:
            am, ar = np.zeros(len(kF)), np.zeros(len(kF))
        if k <= gB.deg:
            bm, br = gB.c[k].to_mr(N)
            nvT += arb(gB.c[k].norm("Y", kmin=N + 1))
        else:
            bm, br = np.zeros(len(kF)), np.zeros(len(kF))
        vm, vr = np.where(mR, bm, am), np.where(mR, br, ar)
        vm, vr = vm / kwF, (vr / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(vm / kwF) + mr.ETA
        VFm[k, posF[posF >= 0]] = vm[posF >= 0]
        VFr[k, posF[posF >= 0]] = vr[posF >= 0]
    for k in range(degv + 1):
        ev = arb(0)
        if k <= dx:
            for i in np.nonzero(ellv)[0]:
                ev += arb(float(ellv[i])) * arb(float(Rc[k, i]))
        if k == 0:
            ev -= arb(rho)
        VFm[k, iL], VFr[k, iL] = cheb.ball_to_mr(ev)
    ng = Gt.sup_norm("Y")
    npY, nrY, nlam = Pt.sup_norm("Y"), Rt.sup_norm("Y"), Lt.sup_norm("Y")
    delta = upper(A(e) * A(ng) * (A(nlam) + 3 * A(npY) + 3 * A(nrY)))
    rho_v = upper(A(e) * A(ng) * (A(nlam) * (A(npY) + A(nrY)) + A(1.5) * A(npY) ** 2 + 3 * A(npY) * A(nrY)))
    nvT = upper(nvT + A(rho_v))
    eps_g = (Gt * (Lt - Pt * arb(2)) - 1).sup_norm("Y")
    nP2 = upper(A((Gt * (Pt.dabs() + 1)).sup_norm("Y")) + A(ng) * A(tau1) * A(npY))
    nP3 = (Gt * Pt.deriv()).sup_norm("Y")
    nP4 = (Gt * (Lt - Pt)).sup_norm("Y")
    eps_p = A(eps_g) + (A(nP2) + A(nP3) + A(tauN) * A(nP4) + A(tau1) * A(ng) * A(npY)) / (N + 1)
    ngr = (Gt * Rt).sup_norm("Y")
    nQ2 = upper(A((Gt * Rt.dabs()).sup_norm("Y")) + A(ng) * A(tau1) * A(nrY))
    nQ3 = (Gt * Rt.deriv()).sup_norm("Y")
    eps_off = 2 * A(ngr) + (A(nQ2) + A(nQ3) + A(tauN) * A(ngr) + A(tau1) * A(ng) * A(nrY)) / (N + 1)
    eps = upper(eps_p + eps_off)
    gamma = upper(4 * A(coth) * A(ng))
    say(f"sup ||P-part||_Y <= {Fp.sup_norm('Y'):.3e}  sup ||R-part||_Y <= {Lr.sup_norm('Y'):.3e}  sup ||v_T|| <= "
        f"{nvT:.3e}  eps_g <= {eps_g:.3e}  eps_p <= {upper(eps_p):.4f}  eps_off <= {upper(eps_off):.4f}  "
        f"eps <= {eps:.4f}  sup ||g|| <= {ng:.2f}  delta <= {delta:.2e}  rho_v <= {rho_v:.2e}  (deg v = {degv})")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11 and its blocks at a point t
    kwK = ob.kweight((0, K))
    Ksig = K + M + Mg + 1

    def inputs(tb, mid_only=False):
        pm_, pr_ = cheb.eval_coeffs(Pc, tb)
        rm_, rr_ = cheb.eval_coeffs(Rc, tb)
        lm_, lr_ = cheb.eval_coeffs(Lc[:, None], tb)
        gm_, gr_ = cheb.eval_coeffs(Gc, tb)
        sig, sigr = sigma_at(Psym, ks, tb, Ksig)
        pr_[~inP_M], rr_[~inR_M], gr_[~gcls_ok] = 0.0, 0.0, 0.0
        if mid_only:
            pr_, rr_, gr_ = None, None, None
            lr_ = np.zeros(1)
            sigr = np.zeros_like(sigr)
        return dict(p=(pm_, pr_), r=(rm_, rr_), lam=(float(lm_[0]), float(lr_[0])), g=(gm_, gr_), sig=(sig, sigr))

    def make_block(inp):
        pm_, pr_ = inp["p"]
        rm_, rr_ = inp["r"]
        lm_, lr_ = inp["lam"]
        gm_, gr_ = inp["g"]
        sig, sigr = inp["sig"]
        Kp, Kr = dp.Kw_float(pm_, sig), dp.Kw_float(rm_, sig)

        def Wp(r_, c_):                                   # Lambda^{-1} g L_p
            return W_block_idx(gm_, pm_, Kp, lm_, r_, c_, S_range, sig, sigr, gr=gr_, wr=pr_, lamr=lr_)

        def Om(r_, c_):                                   # Lambda^{-1} g D^2F[r, .] (rows R, columns P)
            return W_block_idx(gm_, rm_, Kr, 0.0, r_, c_, S_range, sig, sigr, gr=gr_, wr=rr_)

        def block(rows, cols):
            kr, tr = rows
            kc, tc = cols
            rowR, colR = in_cls(kr, tr, clsR), in_cls(kc, tc, clsR)
            Wm = np.zeros((len(kr), len(kc)))
            Wr = np.zeros((len(kr), len(kc)))
            for rm_, cm_, fn in ((~rowR, ~colR, Wp), (rowR, ~colR, Om), (rowR, colR, Wp)):
                if rm_.any() and cm_.any():
                    Xm_, Xr_ = fn((kr[rm_], tr[rm_]), (kc[cm_], tc[cm_]))
                    Wm[np.ix_(rm_, cm_)] = Xm_
                    Wr[np.ix_(rm_, cm_)] = Xr_
            return Wm, Wr

        # lam column: Lambda^{-1} g K^P (p + r), all modes <= K, with the polynomial symbol at the ball t
        sball = [arb(float(m_), float(r_)) for m_, r_ in zip(sig[:M + 1], sigr[:M + 1])]
        G = Trig.from_real(gm_, gr_)
        Pt_ = Trig.from_real(pm_, pr_)
        Rt_ = Trig.from_real(rm_, rr_)
        KPt = Pt_._mapk(lambda k, c: c * sball[abs(int(k))])
        KRt = Rt_._mapk(lambda k, c: c * sball[abs(int(k))])
        lm2, lr2 = (G * (KPt + KRt)).to_mr(K)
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
        for i in np.where(mR)[0]:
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
    for tau in taus:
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
        return Bmid, beta

    # ---------------------------------------------------------------- operator bounds at nM points
    degT11 = dg + dx + D
    nM = dB + degT11 + 1
    rec = dict(z=[], z2=[], nB=[], nT21=[], e21B=[], e12B=[])
    for j, tb in enumerate(cheb.nodes(nM)):
        T11m, T11r, block, lam_col = assemble(inputs(tb))
        Bmid, beta = B_at(tb)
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
    # the operators with the true symbol
    nBs, dl = A(sup["nB"]), A(delta)
    for key in ("z", "z2", "e21B", "e12B"):
        sup[key] = upper(A(sup[key]) + nBs * dl)
    sup["nT21"] = upper(A(sup["nT21"]) + dl)
    say(f"factors: Lebesgue {fac['z']:.3f} with {nM} points, {fac['nT21']:.3f} for T21 (degree {degT11}), "
        f"{fac['nB']:.3f} for B (degree {dB})")
    say(f"uniform: z <= {sup['z']:.3e}  z' <= {sup['z2']:.3e}  ||B|| <= {sup['nB']:.4e}  ||T21|| <= "
        f"{sup['nT21']:.3e}  ||T21 B|| <= {sup['e21B']:.4f}  ||B T12|| <= {sup['e12B']:.4f}")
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
    supBv = upper(arb(LV) * arb(max(nBv)) + nBs * A(rho_v))
    say(f"sup ||B v_F|| <= {supBv:.3e} (factor {LV:.3f} with {nV} points)")
    Bs.clear()

    res = dict(input=path, input_sha256=nk.sha256(path), stage=stage, form="desing0", rho=rho,
               mu0=mu0, mu1=mu1, M=M, Mg=Mg, N=N, K=K, dx=dx, dg=dg, dB=dB, D=D, ks=ks, e=e, delta=delta,
               rho_v=rho_v, nM=nM, nV=nV, kernel=mr.kernel_id(), coth=coth, tau_1=tau1, tau_N1=tauN, eps_g=eps_g,
               eps_p=upper(eps_p), eps_off=upper(eps_off), eps=eps, norm_g=ng, norm_vT=nvT, nodes=rec,
               max_norm_Bm=nBmax)
    res.update(constants(sup["z"], sup["nB"], sup["nT21"], sup["e21B"], sup["e12B"], eps, supBv, nvT, gamma, say,
                         z2=sup["z2"]))
    if res["proved"]:
        res.update(checks(stage, Pc, Rc, Lc, mu0, mu1, res["r"], coth, say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(stage, Pc, Rc, Lc, mu0, mu1, r, coth, say):
    """For all t, for the zero with ||p - pbar||_X + ||r - rbar||_X + |lam - lambar| (+ |beta|) <= r: the
    conditions of the lemma on finite depth for p (as in verify_dseg.checks, with lam(t) in place of lam), a_6(p)
    bounded away from 0 at P6b, the modes k <= 12 of p and of r bounded away from 0, and the mean depth
    h - a_0(p) at the ends."""
    out = {}
    rb = arb(r)
    M = ob.nmodes(Pc[0])
    Pt = ChebTrig.from_arrays(Pc)
    Lt = ChebTrig.scalar(Lc)

    def coef(C, idx):
        return [arb(float(x)) for x in C[:, idx]]

    def coef_lower(C, idx, k):
        return lower(arb(cheb.poly_lower_abs(coef(C, idx))) - rb / k)

    S = [arb(0)] + [sum((abs(arb(float(x))) for x in np.concatenate([Pc[:, k], Pc[:, M + k]])), arb(0))
                    for k in range(1, M + 1)]
    q = Lt - Pt * arb(2)
    gq = Pt.dabs() + 1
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
    m1 = arb(mu1)
    tw = sum((tau_mu(k, m1) * S[k] for k in range(1, M + 1)), arb(0))
    mK = lower(arb(mg) - tw)
    out["min_lam_minus_2w_lower"] = mq
    out["min_1_plus_Kw_lower"] = mK
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(arb(mK) > arb(coth) * rb * (1 + 1e-12))
    sb = sum((arb(k) * 2 * m1 ** (arb(k) / 2) / (1 - m1 ** k) * S[k] for k in range(1, M + 1)), arb(0))
    s1 = 2 * m1.sqrt() / (1 - m1)
    bottom = 1 - sb - s1 * rb
    out["min_bottom_lower"] = lower(bottom)
    out["bottom"] = bool(bottom > 0)
    say(f"for all t: min(lam - 2 pbar) >= {mq:.4e}, min(1 + K_h pbar) >= {mK:.4e}, bottom >= "
        f"{out['min_bottom_lower']:.4f}  (regular: {out['regular']}, graph: {out['graph']}, bottom: {out['bottom']})")
    if stage == "p6b":
        a6 = coef_lower(Pc, 6, 6)
        out["a6_lower"] = a6
        out["beta_zero"] = bool(a6 > 0)
        say(f"for all t: |a_6(p)| bounded away from 0 by {a6:.3e} (beta = 0: {out['beta_zero']})")
    for name, C in (("p", Pc), ("r", Rc)):
        nz = [k for k in range(1, 13) if max(coef_lower(C, k, k), coef_lower(C, M + k, k)) > 0]
        out[f"nonzero_modes_of_{name}_le_12"] = nz
        say(f"modes k <= 12 with a coefficient of {name} bounded away from zero for all t: {nz}")
    for tname, sgn, mu in (("end", 1, mu1), ("start", -1, mu0)):
        if mu == 0:
            continue
        a0 = sum((arb(float(Pc[k, 0])) * sgn ** k for k in range(Pc.shape[0])), arb(0))
        dep = depth_of(arb(mu)) - a0 + arb(0, r)
        out[f"depth_{tname}_lower"], out[f"depth_{tname}_upper"] = lower(dep), upper(dep)
        say(f"mean depth at t = {sgn:+d} (h = {float(depth_of(arb(mu)).mid()):.6f}): [{lower(dep):.10f}, "
            f"{upper(dep):.10f}]")
    return out


if __name__ == "__main__":
    if not sys.argv[1:]:
        print(__doc__)
    elif sys.argv[1] == "prepare":
        a = sys.argv[2:]
        prepare(a[0], float(a[1]), float(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), int(a[7]), int(a[8]),
                a[9])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
