"""Computer-assisted proof of a curve of solutions on water of finite depth, with the depth as the parameter.

With mu = exp(-2h) in [0, 1), h the depth of the conformal strip (mu = 0 is infinite depth), the symbol of K_h
(nsw/depth.py) is
    sigma_k = k (1 + mu^k) / (1 - mu^k) = k + tau_k(mu),   tau_k(mu) = 2k mu^k / (1 - mu^k)   (k >= 1),
which is analytic in |mu| < 1 and increasing in mu >= 0.  A segment is an interval [mu0, mu1], 0 <= mu0 < mu1 < 1,
with mu(t) = (mu0 + mu1)/2 + (mu1 - mu0)/2 t for t in [-1, 1], and the system is that of nsw/verify_depth.py at
the fixed lam,
    G(w, beta; t) = ( F_{h(t)}(w, lam) + beta sin(6u),  b_6(w) ),
proved for all t at once as in nsw/verify_seg.py: the center wbar(t) (degree dx, b_6 = 0) and g(t) (degree dg)
are Chebyshev polynomials in t, and B(t) is the interpolant of inverses at dB + 1 Chebyshev points.

The symbol as a polynomial in t.  For 1 <= k <= ks, P_k(t) is the interpolant of tau_k(mu(t)) at the D + 1
Chebyshev points of the first kind (computed in ball arithmetic), and P_k = 0 for k > ks.  The interpolation
error at Chebyshev points of the first kind is at most twice the sum of the absolute values of the Chebyshev
coefficients of degree > D (by aliasing, every coefficient of degree m > D enters the interpolant at most once,
with the factor +-1, or not at all), and the coefficient of degree m of a function bounded by M_k on the Bernstein
ellipse E_rho is at most 2 M_k rho^{-m}.  So |tau_k(mu(t)) - P_k(t)| <= 4 M_k rho^{-D} / (rho - 1), where
M_k = 2k R^k / (1 - R^k) bounds tau_k on the disc |mu| <= R = |mu_m| + |mu_h| (rho + 1/rho)/2 < 1, which contains
the image of E_rho.  For k > ks, |tau_k| <= tau_{ks+1}(mu1) (tau_k decreases in k).  Let e be the largest of
these bounds.

The blocks are those of the operator K^P with the symbol k + P_k(t), which is a polynomial in t: the blocks of
T^P(t) = A(t) DG^P(wbar(t)) have degree dg + dx + D, and the residual A G^P(wbar) degree dg + 2dx + D.  With the
multiplier E with the symbol sigma_k - k - P_k(t), ||E f||_Y <= e ||f||_Y, and
    DF_h(w) - DF^P(w) = lam E - M_{E w} - M_w E - E M_w,     F_h(w) - F^P(w) = lam E w - w E w - E(w^2)/2,
so that ||A (DG - DG^P)(wbar)|| <= delta = e sup||g||_Y (lam + 3 sup||wbar||_Y) (X -> X, using ||f||_Y <=
||f||_X) and ||A (G - G^P)(wbar)|| <= rho_v = e sup||g||_Y (lam sup||wbar||_Y + 3/2 sup||wbar||_Y^2).  The
bounds of the proof for T^P are enlarged accordingly: ||I - B T11|| and ||I - T11 B|| by ||B|| delta, ||T21|| by
delta, ||T21 B|| and ||B T12|| by ||B|| delta, ||B v_F|| by ||B|| rho_v and ||v_T|| by rho_v.  The tail bound
(nsw/verify_depth.py) and the second derivative, gamma = 4 coth(h) sup||g||_Y, use the true symbol, with
tau_k(mu) <= tau_k(mu1), coth(h) = (1 + mu)/(1 - mu) <= (1 + mu1)/(1 - mu1), and
||g(1 + K_h w)||_Y <= ||g(1 + |D|w)||_Y + ||g||_Y tau_1(mu1) ||w||_Y.

For every t the Newton-Kantorovich argument gives exactly one zero (w(t), beta(t)) within r_+ of
(wbar(t), 0), with ||w(t) - wbar(t)||_X + |beta(t)| <= r, and t -> w(t) is continuous (verify_seg.py).  The
checks of nsw/verify_depth.py are made for all t.  Segments are joined to each other and to the wave w_1 of
deep water by `join` (the systems coincide at a common value of mu, and at mu = 0 the system is that of
nsw/verify_point.py).

Usage:
  python -m nsw.verify_dseg prepare start.npz mu0 mu1 M Mg dx dg dB D out.npz   (floating point)
  python -m nsw.verify_dseg prove seg.npz N out.json                            (rigorous)
  python -m nsw.verify_dseg join out.json point.npz point.json seg1.npz seg1.json seg2.npz seg2.json ...
"""
import json
import sys
import time

import numpy as np
from flint import acb, acb_poly, arb

from . import cheb
from . import depth as dp
from . import mr
from . import nk
from . import opblocks as ob
from .cheb import ChebTrig
from .trig import Trig, lower, upper
from .verify_point import trig_min
from .verify_seg import constants, eval_mr_coeffs, mr_add, mr_scale

U = mr.U


# ------------------------------------------------------------------------------------------------ the symbol
def mu_ball(mu0, mu1):
    """Center and half-width of [mu0, mu1] (exact in arb)."""
    return (arb(mu0) + arb(mu1)) / 2, (arb(mu1) - arb(mu0)) / 2


def tau_mu(k, mu):
    """tau_k(mu) = 2k mu^k / (1 - mu^k) for a ball mu."""
    p = mu ** k
    return 2 * k * p / (1 - p)


def depth_of(mu):
    """h = -log(mu) / 2 as a ball (mu > 0)."""
    return -arb(mu).log() / 2


def symbol_poly(mu0, mu1, D, thresh=1e-17):
    """Chebyshev coefficients (balls) of the interpolants P_k of tau_k(mu(t)) at D + 1 points, k = 1..ks, and
    the bound e for |tau_k - P_k| over all k >= 1 and t in [-1, 1] (P_k = 0 for k > ks)."""
    mm, mh = mu_ball(mu0, mu1)
    m1 = arb(mu1)
    ks = 1
    while upper(tau_mu(ks + 1, m1)) > thresh:
        ks += 1
    e_tail = upper(tau_mu(ks + 1, m1))
    tn = cheb.nodes(D + 1)
    Tv = [cheb.T_values(t, D) for t in tn]
    P = {}
    errs = {}
    rhos = np.geomspace(1.01, 1e6, 400)
    for k in range(1, ks + 1):
        vals = [tau_mu(k, mm + mh * t) for t in tn]
        co = []
        for j in range(D + 1):
            s = sum((v * T[j] for v, T in zip(vals, Tv)), arb(0)) * 2 / (D + 1)
            co.append(s / 2 if j == 0 else s)
        P[k] = co
        if mu1 == mu0:
            errs[k] = 0.0
            continue
        best = np.inf
        for rho in rhos:
            rb = arb(float(rho))
            R = abs(mm) + abs(mh) * (rb + 1 / rb) / 2
            if not R < 1:
                break
            Mk = 2 * k * R ** k / (1 - R ** k)
            best = min(best, upper(4 * Mk * rb ** (-D) / (rb - 1)))
        errs[k] = best
    e = max(max(errs.values()), e_tail)
    return P, ks, e, errs, e_tail


def sigma_at(P, ks, t, K):
    """Midpoints and radii of k + P_k(t) for k = 0..K (sigma_0 = 0; k exactly for k > ks)."""
    mid = np.arange(K + 1, dtype=float)
    rad = np.zeros(K + 1)
    D = len(P[1]) - 1
    T = cheb.T_values(t, D)
    for k in range(1, ks + 1):
        v = arb(k) + sum((c * x for c, x in zip(P[k], T)), arb(0))
        mid[k], rad[k] = cheb.ball_to_mr(v)
    return mid, rad


def low_modes(f, ks):
    """The Trig f restricted to the modes |k| <= ks."""
    if f.n <= ks:
        return f
    co = f.coeffs()
    return Trig(acb_poly(co[f.n - ks:f.n + ks + 1]), ks)


def k_poly(Ft, P, ks):
    """K^P applied to a ChebTrig: |D| f + sum_k P_k(t) (mode k of f), as a ChebTrig."""
    D = len(P[1]) - 1
    out = list(Ft.dabs().c) + [None] * D
    half = arb(0.5)
    for i, c in enumerate(Ft.c):
        low = low_modes(c, ks)
        for j in range(D + 1):
            q = low._mapk(lambda k, v, j=j: v * P[abs(k)][j] if 1 <= abs(k) <= ks else acb(0)) * half
            for m in (i + j, abs(i - j)):
                out[m] = q if out[m] is None else out[m] + q
    return ChebTrig([x if x is not None else Trig.constant(arb(0)) for x in out])


# ------------------------------------------------------------------------------------------------ blocks
def L_block_mr(w, wr, Kw, lam, rows, cols, sig, sigr):
    """depth.L_block for every w in the ball with the coefficient radii wr about w (None: exact).  L is affine in
    w, and the deviation of an entry is at most [M_{(sig + sigr) wr}]^abs_{kj} + (s_k + s_j) [M_{wr}]^abs_{kj}
    with s = sig + sigr (as in opblocks.L_block)."""
    Lm, Lr = dp.L_block(w, Kw, lam, rows, cols, sig, sigr)
    if wr is not None:
        kr, _ = ob.layout(*rows)
        jc, _ = ob.layout(*cols)
        s = (sig + sigr) * (1 + 2 * U)
        kk = s[kr][:, None] + s[jc][None, :]
        Rw = ob.mult_block(dp._scaled_abs(wr, s), rows, cols, absval=True) + ob.mult_block(wr, rows, cols,
                                                                                          absval=True) * kk
        Lr = Lr + Rw * (1 + 8 * U)
    return Lm, Lr


def W_block_mr(g, gr, w, wr, Kw, lam, rows, cols, sig, sigr):
    """depth.W_block for all g, w in the balls with the radii gr, wr."""
    Mg, M = ob.nmodes(g), ob.nmodes(w)
    inner = (max(0, rows[0] - Mg, cols[0] - M), min(rows[1] + Mg, cols[1] + M))
    Gm, Gr = ob.mult_block_mr(g, rows, inner, fr=gr)
    Lm, Lr = L_block_mr(w, wr, Kw, lam, inner, cols, sig, sigr)
    Cm, Cr = mr.matmul(Gm, Gr, Lm, Lr)
    del Gm, Gr, Lm, Lr
    kw = ob.kweight(rows)[:, None]
    Wm = Cm / kw
    Wr = (Cr / kw) * (1 + 2 * U) + (1.01 * U) * np.abs(Wm) + mr.ETA
    mr.check_finite(Wm, Wr)
    return Wm, Wr


# ------------------------------------------------------------------------------------------------ data
def prepare(start, mu0, mu1, M, Mg, dx, dg, dB, D, out):
    """Newton's method at the fixed lam of start.npz (a wave on deep water) at the dx + 1 Chebyshev points of
    [mu0, mu1], reached by continuation in the depth, and g = 1/(lam - 2 wbar(t)) at dg + 1 points."""
    from . import numerics as nm
    t0 = time.time()
    d = np.load(start)
    x, lam = nm.pad(d["x"].astype(float), M), float(d["lam"])

    def h_of(mu):
        return np.inf if mu == 0 else -0.5 * np.log(mu)

    steps = [h for h in (12, 8, 6, 5, 4, 3.5, 3, 2.5, 2, 1.75, 1.5, 1.25, 1.1, 1.0, 0.9, 0.8)
             if np.exp(-2 * h) < mu0]
    for h in steps:
        x, beta, res = dp.newton(x, lam, h)
        print(f"h = {h}: residual {res:.1e}", flush=True)
    tn = cheb.nodes_float(dx + 1)
    sols = {}
    for t in sorted(tn):                                # increasing mu
        mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
        x, beta, res = dp.newton(x, lam, h_of(mu))
        sols[t] = x.copy()
        print(f"t = {t:+.4f} mu = {mu:.6e} h = {h_of(mu):.4f}: residual {res:.1e}, beta {beta:.1e}, "
              f"a_0 {x[0]:+.8e}", flush=True)
    Xc = cheb.coeffs_from_values([sols[t] for t in tn])
    Xc[:, M + 6] = 0.0
    kk = np.maximum(nm.kvec(M), 1).astype(float)
    err = 0.0
    for t in np.linspace(-1, 1, 7):
        mu = (mu0 + mu1) / 2 + (mu1 - mu0) / 2 * t
        tj = min(sols, key=lambda s: abs(s - t))
        xt, _, _ = dp.newton(sols[tj], lam, h_of(mu))
        e = float((np.abs(cheb.eval_float(Xc, t) - xt) * kk).sum())
        err = max(err, e)
        print(f"  test t = {t:+.3f}: ||wbar(t) - w||_X = {e:.2e}", flush=True)
    G = []
    for t in cheb.nodes_float(dg + 1):
        wg = nm.to_grid(cheb.eval_float(Xc, t), nm.grid_size(max(M, Mg) * 4))
        G.append(nm.from_grid(1.0 / (lam - 2 * wg), Mg))
    Gc = cheb.coeffs_from_values(G)
    np.savez(out, X=Xc, G=Gc, lam=lam, mu0=float(mu0), mu1=float(mu1), dB=int(dB), D=int(D))
    print(f"prepared {out}: mu in [{mu0!r}, {mu1!r}] (h from {h_of(mu0):.4f} to {h_of(mu1):.4f}) M={M} Mg={Mg} "
          f"dx={dx} dg={dg} dB={dB} D={D}; interpolation error {err:.2e} [{time.time() - t0:.0f}s]", flush=True)


# ------------------------------------------------------------------------------------------------ the proof
def eye_minus_norm(Lm, Lr, Rm, Rr, w, width=1024):
    """Upper bound for the norm of I - L R in the weighted l1 norm with the weights w (the largest weighted column
    sum), computed on blocks of columns of R to save memory.  Every entry of a block and its radius are those of
    the product of the whole matrices (the kernel computes each entry by the same loop over the inner dimension),
    so the bound is the same as with one product."""
    n = Rm.shape[1]
    out = 0.0
    for c0 in range(0, n, width):
        c1 = min(c0 + width, n)
        Cm, Cr = mr.matmul(Lm, Lr, Rm[:, c0:c1], None if Rr is None else Rr[:, c0:c1])
        Im = np.zeros_like(Cm)
        Im[np.arange(c0, c1), np.arange(c1 - c0)] = 1.0
        Em, Er = mr.add(Im, np.zeros_like(Cm), -Cm, Cr)
        del Cm, Cr, Im
        out = max(out, float(mr.col_norms(Em, Er, w, w[c0:c1]).max()))
    return out


def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    Xc, Gc, lam = d["X"], d["G"], float(d["lam"])
    mu0, mu1, dB, D = float(d["mu0"]), float(d["mu1"]), int(d["dB"]), int(d["D"])
    M, Mg = ob.nmodes(Xc[0]), ob.nmodes(Gc[0])
    dx, dg = Xc.shape[0] - 1, Gc.shape[0] - 1
    K = N + M + Mg
    assert N >= M and Mg + 6 <= N and not Xc[:, M + 6].any() and M >= 30
    assert lam > 0, "the bounds delta and rho_v are written for lam > 0"
    assert 0 <= mu0 < mu1 < np.exp(-1.0)
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  mu in [{mu0!r}, {mu1!r}]  M={M} Mg={Mg} N={N} K={K} "
        f"dx={dx} dg={dg} dB={dB} D={D} lam={lam!r}")
    P, ks, e, errs, e_tail = symbol_poly(mu0, mu1, D)
    m1 = arb(mu1)
    tau1, tauN = upper(tau_mu(1, m1)), upper(tau_mu(N + 1, m1))
    coth = upper((1 + m1) / (1 - m1))
    say(f"symbol: ks = {ks}, max interpolation error {max(errs.values()):.2e}, tail {e_tail:.2e}; e <= {e:.2e}; "
        f"tau_1 <= {tau1:.3e}, tau_(N+1) <= {tauN:.3e}, coth(h) <= {coth:.6f}")

    # ---------------------------------------------------------------- residual, eps, gamma
    Wt, Gt = ChebTrig.from_arrays(Xc), ChebTrig.from_arrays(Gc)
    lamb = arb(lam)
    KW = k_poly(Wt, P, ks)
    Ares = KW * lamb - Wt - Wt * KW - k_poly(Wt * Wt, P, ks) * arb(0.5)
    gA = Gt * Ares
    degv = gA.deg
    n = 2 * N + 2
    kwF = ob.kweight((0, N))
    VFm = np.zeros((degv + 1, n))
    VFr = np.zeros((degv + 1, n))
    nvT = arb(0)
    for k in range(degv + 1):
        am, ar = gA.c[k].to_mr(N)
        nvT += arb(gA.c[k].norm("Y", kmin=N + 1))
        VFm[k, :n - 1] = am / kwF
        VFr[k, :n - 1] = (ar / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(am / kwF) + mr.ETA
    nres = Ares.sup_norm("Y")
    ng = Gt.sup_norm("Y")
    nw = Wt.sup_norm("Y")
    A = lambda v: arb(float(v))  # noqa: E731
    delta = upper(A(e) * A(ng) * (lamb + 3 * A(nw)))
    rho_v = upper(A(e) * A(ng) * (lamb * A(nw) + A(1.5) * A(nw) ** 2))
    nvT = upper(nvT + A(rho_v))
    eps_g = (Gt * (lamb - Wt * arb(2)) - 1).sup_norm("Y")
    nP2 = upper(A((Gt * (Wt.dabs() + 1)).sup_norm("Y")) + A(ng) * A(tau1) * A(nw))
    nP3 = (Gt * Wt.deriv()).sup_norm("Y")
    nP4 = (Gt * (lamb - Wt)).sup_norm("Y")
    eps = upper(A(eps_g) + (A(nP2) + A(nP3) + A(tauN) * A(nP4) + A(tau1) * A(ng) * A(nw)) / (N + 1))
    gamma = upper(4 * A(coth) * A(ng))
    say(f"sup ||F^P(wbar)||_Y <= {nres:.3e}  sup ||v_T|| <= {nvT:.3e}  eps_g <= {eps_g:.3e}  eps <= {eps:.4f}  "
        f"sup ||g|| <= {ng:.2f}  delta <= {delta:.2e}  rho_v <= {rho_v:.2e}  (deg v = {degv})")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11 and its blocks at a point t
    Ksig = K + M + Mg + 1

    def inputs(tb, mid_only=False):
        wm, wr = cheb.eval_coeffs(Xc, tb)
        gm, gr = cheb.eval_coeffs(Gc, tb)
        sig, sigr = sigma_at(P, ks, tb, Ksig)
        if mid_only:
            wr, gr, sigr = None, None, np.zeros_like(sigr)
        else:
            wr[M + 6] = 0.0                                # b_6(wbar(t)) = 0 exactly
        return dict(w=(wm, wr), g=(gm, gr), sig=(sig, sigr))

    def make_block(inp):
        wm, wr = inp["w"]
        gm, gr = inp["g"]
        sig, sigr = inp["sig"]
        Kw = dp.Kw_float(wm, sig)

        def block(rows, cols):
            return W_block_mr(gm, gr, wm, wr, Kw, lam, rows, cols, sig, sigr)
        return block

    def assemble(inp):
        block = make_block(inp)
        gm, gr = inp["g"]
        T11m = np.zeros((n, n))
        T11r = np.zeros((n, n))
        for rows in nk.chunks(0, N, chunk):
            Wm, Wr = block(rows, (0, N))
            idx = nk.index_in(rows, (0, N))
            T11m[idx, :n - 1] = Wm
            T11r[idx, :n - 1] = Wr
        Pm, Pr = ob.mult_block_mr(gm, (0, N), (6, 6), fr=gr)      # columns cos 6, sin 6 of M_g
        T11m[:n - 1, n - 1] = Pm[:, 1] / kwF
        T11r[:n - 1, n - 1] = (Pr[:, 1] / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(T11m[:n - 1, n - 1]) + mr.ETA
        T11m[n - 1, N + 6] = 1.0                                  # the row of b_6
        return T11m, T11r, block

    def t21_blocks(block):
        for rows in nk.chunks(N + 1, K, chunk):
            Wm, Wr = block(rows, (0, N))
            yield (np.hstack([Wm, np.zeros((Wm.shape[0], 1))]), np.hstack([Wr, np.zeros((Wr.shape[0], 1))]),
                   ob.kweight(rows))

    def t12_blocks(block):
        for cols in nk.chunks(N + 1, K, chunk):
            Wm, Wr = block((0, N), cols)
            yield (np.vstack([Wm, np.zeros((1, Wm.shape[1]))]), np.vstack([Wr, np.zeros((1, Wr.shape[1]))]),
                   ob.kweight(cols))

    wF = np.concatenate([kwF, [1.0]])

    # ---------------------------------------------------------------- B_m at dB + 1 points
    taus = cheb.nodes(dB + 1)
    Bs, nBm = [], []
    for tau in taus:
        T11m, _, _ = assemble(inputs(tau, mid_only=True))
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
        T11m, T11r, block = assemble(inputs(tb))
        Bmid, beta = B_at(tb)
        nT11 = float(mr.col_norms(T11m, T11r, wF, wF).max())
        z = (eye_minus_norm(Bmid, None, T11m, T11r, wF) + beta * nT11) * (1 + 1e-12)
        z2 = (eye_minus_norm(T11m, T11r, Bmid, None, wF) + beta * nT11) * (1 + 1e-12)
        del T11m, T11r
        nB = (float(mr.col_norms(Bmid, None, wF, wF).max()) + beta) * (1 + 1e-12)
        acc_T21B, acc_T21 = np.zeros(n), np.zeros(n)
        nbl = 0
        for Wm, Wr, wr in t21_blocks(block):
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

    res = dict(input=path, input_sha256=nk.sha256(path), mu0=mu0, mu1=mu1, lam=lam, M=M, Mg=Mg,
               N=N, K=K, dx=dx, dg=dg, dB=dB, D=D, ks=ks, e=e, delta=delta, rho_v=rho_v, nM=nM, nV=nV,
               kernel=mr.kernel_id(), coth=coth, tau_1=tau1, tau_N1=tauN, eps_g=eps_g, eps=eps, norm_g=ng,
               norm_w=nw, norm_residual=nres, norm_vT=nvT, nodes=rec, max_norm_Bm=nBmax)
    res.update(constants(sup["z"], sup["nB"], sup["nT21"], sup["e21B"], sup["e12B"], eps, supBv, nvT, gamma, say,
                         z2=sup["z2"]))
    if res["proved"]:
        res.update(checks(Xc, lam, mu0, mu1, res["r"], coth, say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(Xc, lam, mu0, mu1, r, coth, say):
    """The conditions of the lemma on finite depth and the asymmetry, for all t, for the zero w(t) with
    ||w(t) - wbar(t)||_X + |beta(t)| <= r."""
    out = {}
    rb = arb(r)
    M = ob.nmodes(Xc[0])
    Wt = ChebTrig.from_arrays(Xc)

    def coef(idx):
        return [arb(float(x)) for x in Xc[:, idx]]

    def coef_lower(idx, k):
        return lower(arb(cheb.poly_lower_abs(coef(idx))) - rb / k)

    # sup over t of |a_k(wbar(t))| + |b_k(wbar(t))|: the sums of the absolute Chebyshev coefficients
    S = [arb(0)] + [sum((abs(arb(float(x))) for x in np.concatenate([Xc[:, k], Xc[:, M + k]])), arb(0))
                    for k in range(1, M + 1)]
    a6 = coef_lower(6, 6)
    out["a6_lower"] = a6
    out["beta_zero"] = bool(a6 > 0)
    pi = arb.pi()
    worst = np.inf
    detail = []
    for m in range(12):
        u0 = pi * m / 6
        best, bestk = -np.inf, None
        for k in range(1, 31):
            sk, ck = (k * u0).sin(), (k * u0).cos()
            im = [(a * sk - b * ck) / 2 for a, b in zip(coef(k), coef(M + k))]
            mg_ = lower(arb(cheb.poly_lower_abs(im, pieces=16)) - rb / (2 * k))
            if mg_ > best:
                best, bestk = mg_, k
            if best > 1e-7:
                break
        worst = min(worst, best)
        detail.append((m, bestk, best))
    out["asymmetry_margin"] = worst
    out["asymmetry_detail"] = detail
    out["nonsymmetric"] = bool(worst > 0)
    say(f"for all t: a_6 bounded away from 0 by {a6:.3e} (beta = 0: {out['beta_zero']}); asymmetry margin "
        f"{worst:.3e} (non-symmetric: {out['nonsymmetric']})")
    c1 = max(coef_lower(1, 1), coef_lower(M + 1, 1))
    out["c1_lower"] = c1
    out["period_2pi"] = bool(c1 > 0)
    say(f"for all t: max(|a_1|, |b_1|) - r >= {c1:.3e} (minimal period 2 pi: {out['period_2pi']})")
    # lam - 2w and 1 + |D| w on a grid of t with the Markov bound for the derivative in t
    q = (Wt * arb(-2)) + arb(lam)
    gq = Wt.dabs() + 1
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
    # 1 + K_h wbar >= 1 + |D| wbar - sum_k tau_k(mu1) (|a_k| + |b_k|), and ||K_h (w - wbar)||_inf <= coth(h) r
    m1 = arb(mu1)
    tw = sum((tau_mu(k, m1) * S[k] for k in range(1, M + 1)), arb(0))
    mK = lower(arb(mg) - tw)
    out["min_lam_minus_2w_lower"] = mq
    out["min_1_plus_Kw_lower"] = mK
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(arb(mK) > arb(coth) * rb * (1 + 1e-12))
    # the bottom: nu >= 1 - sum_k k s_k(mu1) (|a_k| + |b_k|) - s_1(mu1) r with s_k(mu) = 1/sinh(k h) =
    # 2 mu^(k/2) / (1 - mu^k), which increases in mu
    sb = sum((arb(k) * 2 * m1 ** (arb(k) / 2) / (1 - m1 ** k) * S[k] for k in range(1, M + 1)), arb(0))
    s1 = 2 * m1.sqrt() / (1 - m1)
    bottom = 1 - sb - s1 * rb
    out["min_bottom_lower"] = lower(bottom)
    out["bottom"] = bool(bottom > 0)
    say(f"for all t: min(lam - 2 wbar) >= {mq:.4e}, min(1 + K_h wbar) >= {mK:.4e}, bottom >= "
        f"{out['min_bottom_lower']:.4f}  (regular: {out['regular']}, graph: {out['graph']}, bottom: {out['bottom']})")
    # the mean depth h - a_0(w) at the end points (t = -1 only if mu0 > 0) and the speed at t = 1
    for tname, sgn, mu in (("end", 1, mu1), ("start", -1, mu0)):
        if mu == 0:
            continue
        a0 = sum((arb(float(Xc[k, 0])) * sgn ** k for k in range(Xc.shape[0])), arb(0))
        dep = depth_of(arb(mu)) - a0 + arb(0, r)
        out[f"depth_{tname}_lower"], out[f"depth_{tname}_upper"] = lower(dep), upper(dep)
        say(f"mean depth at t = {sgn:+d} (h = {float(depth_of(arb(mu)).mid()):.6f}): [{lower(dep):.10f}, "
            f"{upper(dep):.10f}]")
    return out


# ------------------------------------------------------------------------------------------------ junctions
def end_value(Xc, sgn):
    """The coefficients of wbar(+-1) = sum_k (+-1)^k X_k as balls."""
    return [sum((arb(float(Xc[k, i])) * sgn ** k for k in range(Xc.shape[0])), arb(0)) for i in range(Xc.shape[1])]


def xnorm_diff(a, b):
    """||a - b||_X for lists of balls (real layouts) of possibly different lengths."""
    Ma, Mb = (len(a) - 1) // 2, (len(b) - 1) // 2
    M = max(Ma, Mb)

    def get(v, Mv, i):
        if i == 0:
            return v[0]
        k = i if i <= M else i - M
        if k > Mv:
            return arb(0)
        return v[k] if i <= M else v[Mv + k]

    s = arb(0)
    for i in range(2 * M + 1):
        k = i if i <= M else i - M
        s += max(k, 1) * abs(get(a, Ma, i) - get(b, Mb, i))
    return s


def join(out, point_npz, point_json, *segs):
    """The zero of the point proof (deep water, mu = 0) is the zero of the first segment at t = -1, and the zero
    of each segment at t = 1 is that of the next one at t = -1: the distance of the centers plus the radius r of
    the first proof is below the radius of uniqueness r_+ of the second, and the systems coincide."""
    p = np.load(point_npz)
    pj = json.load(open(point_json))
    assert pj["proved"] and pj["input_sha256"] == nk.sha256(point_npz)
    for key in ("beta_zero", "nonsymmetric", "period_2pi", "regular", "graph"):
        assert pj[key] is True, f"{point_json}: {key} is not proved"
    nk.current_code(pj["code_sha256"], point_json)
    prev = dict(name=point_npz, x=[arb(float(v)) for v in p["x"]], r=pj["r"], mu=0.0, lam=float(p["lam"]))
    rows = []
    ok = True
    for npz, js in zip(segs[::2], segs[1::2]):
        d = np.load(npz)
        rj = json.load(open(js))
        assert rj["proved"] and rj["input_sha256"] == nk.sha256(npz), npz
        for key in ("beta_zero", "nonsymmetric", "period_2pi", "regular", "graph", "bottom"):
            assert rj[key] is True, f"{js}: {key} is not proved"
        nk.current_code(rj["code_sha256"], js)
        assert "verify_dseg.py" in rj["code_sha256"], f"{js}: not a result of verify_dseg.py"
        good = float(d["mu0"]) == prev["mu"] and float(d["lam"]) == prev["lam"]
        dist = upper(xnorm_diff(prev["x"], end_value(d["X"], -1)))
        good = good and bool(arb(dist) + arb(prev["r"]) < arb(rj["r_unique"]))
        rows.append(dict(source=prev["name"], target=npz, mu=prev["mu"], dist=dist, r_source=prev["r"],
                         r_unique=rj["r_unique"], ok=good))
        print(f"{prev['name']} -> {npz} at mu = {prev['mu']!r}: distance {dist:.3e} + r {prev['r']:.3e} < r_+ "
              f"{rj['r_unique']:.3e}: {good}")
        ok = ok and good
        prev = dict(name=npz, x=end_value(d["X"], 1), r=rj["r"], mu=float(d["mu1"]), lam=float(d["lam"]))
    res = dict(ok=ok, junctions=rows, inputs={f: nk.sha256(f) for f in (point_npz, point_json) + segs},
               code_sha256=nk.code_record())
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    if not sys.argv[1:]:
        print(__doc__)
    elif sys.argv[1] == "prepare":
        a = sys.argv[2:]
        prepare(a[0], float(a[1]), float(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), int(a[7]), int(a[8]),
                a[9])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == "join":
        join(*sys.argv[2:])
