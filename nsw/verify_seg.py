"""Computer-assisted proof of a segment of a branch: the system of nsw/segment.py for all parameters t in
[-1, 1] at once.

System (classes P, R, R possibly empty; s = s(t), c = c(t) affine in t; see segment.py):
    H(z, t) = ( F(p, lam) + s^2/2 [Q]_P (+ beta sin 6u),  DF(p, lam) r + s/2 [Q]_R (+ beta sin 6u),
                ell(p + r) - c,  (b_6(p + r)) ),       Q = D^2F[r, r] = -2 r|D|r - |D|(r^2),
with z = (p, r, lam[, beta]) and ||z|| = ||p||_X + ||r||_X + |lam| (+ |beta|).  We require |s| <= 1.
Center zbar(t) = sum_k zbar_k T_k(t) (exact doubles, beta = 0, b_6 = 0), preconditioner
A(t) = diag(Lambda^{-1} M_{g(t)}, 1[, 1]) with g(t) = sum_k g_k T_k(t) in the class P (constant if P is
empty), and T(t) = A(t) DH(zbar(t), t).  The blocks of T(t) are those of nsw/verify_bif.py, with, for
the columns in R, the rows in R of Lambda^{-1} g L_{p + s r} and s times its rows in P, since
DF(p, lam) + s D^2F[r, .] = L_{p + s r} and L_p maps R into R.

Tail (columns j > N >= M):  ||(T - I) h_j|| <= j (eps_p + f eps_off) with eps_p, eps_off as in
verify_bif.py and f = 1 if P is not empty (the columns in P carry the off-diagonal term D^2F[., r] with
factor 1, those in R with factor max(|s|, s^2) <= 1), f = max |s| if P is empty.
Second derivative: ||A (DH(z) - DH(zbar))|| <= 4 ||g||_Y ||z - zbar|| for |s| <= 1 (the terms
s^2 D^2F[dr, r]_P and s D^2F[dr, r]_R together have norm <= max(s^2, |s|) ||D^2F[dr, r]||).

Uniform bounds in t (nsw/cheb.py): norms of trigonometric quantities by the sums of the norms of
their Chebyshev coefficients (residual, tail of v, eps, ||g||); operator norms at the Chebyshev
points of the first kind times the Lebesgue constant, with as many points as the degree of the
operator polynomial plus one.  The approximate inverse is B(t) = sum_m l_m(t) B_m, the Lagrange
interpolant of floating-point inverses B_m of the midpoint of T11 at dB + 1 Chebyshev points; it is
a polynomial of degree dB, and I - B(t) T11(t), T21(t) B(t), B(t) T12(t) are polynomials of degree
dB + deg T11.  At a point t_j, B(t_j) is enclosed by the computed sum Bmid_j and an operator-norm
bound beta_j for the difference (from the radii of the l_m(t_j) and the rounding of the sum), and
beta_j enters the bounds through ||X Y|| <= ||X|| ||Y||.  For every t the constants of the point
proof (nsw/nk.py) are then bounded by the uniform ones, so that the Newton-Kantorovich argument
gives, for every t, exactly one zero z(t) of H(., t) within the radius of uniqueness of zbar(t), and
||z(t) - zbar(t)|| <= r.  By the implicit function theorem and this uniqueness, t -> z(t) is
continuous (in fact real analytic).

Usage: python -m nsw.verify_seg prove seg.npz N out.json
"""
import json
import sys
import time

import numpy as np
from flint import arb

from . import cheb
from . import mr
from . import nk
from . import opblocks as ob
from .cheb import ChebTrig
from .trig import Trig, lower, upper
from .verify_point import trig_min

U = mr.U


def parse_cls(js):
    return tuple((c[0], int(c[1]), tuple(int(x) for x in c[2])) for c in json.loads(js))


def in_cls(k, t, cls):
    out = np.zeros(np.shape(k), dtype=bool)
    for kind, mod, res in cls:
        code = 0 if kind == "cos" else 1
        out |= (t == code) & np.isin(k % mod, res)
    return out


def mr_scale(am, ar, bm, br):
    """Enclosure of the product of a scalar ball (am, ar) and an array (bm, br).  The longest chain of rounded
    operations in the radius has four (|bm| + br, the product with ar, and two additions); the factor 1 + 8 U
    covers seven."""
    m = am * bm
    r = (abs(am) * br + ar * (np.abs(bm) + br) + U * np.abs(m)) * (1 + 8 * U) + mr.ETA
    return m, r


def mr_add(am, ar, bm, br):
    m = am + bm
    return m, (ar + br + U * np.abs(m)) * (1 + 4 * U) + mr.ETA


def eval_mr_coeffs(Cm, Cr, t):
    """Enclosure of sum_k C_k T_k(t) for coefficient vectors with midpoints Cm and radii Cr."""
    d = Cm.shape[0] - 1
    T = cheb.T_values(t, d)
    out_m, out_r = np.zeros(Cm.shape[1]), np.zeros(Cm.shape[1])
    for k in range(d + 1):
        tm, tr = cheb.ball_to_mr(T[k])
        m, r = mr_scale(tm, tr, Cm[k], Cr[k])
        out_m, out_r = mr_add(out_m, out_r, m, r)
    return out_m, out_r


def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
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
    # parameters as Chebyshev polynomials in t: x(t) = (a0 + a1)/2 + (a1 - a0)/2 t (exact in arb)
    pm, ph = (arb(a0) + arb(a1)) / 2, (arb(a1) - arb(a0)) / 2
    s_co = [pm, ph] if desing else [arb(0)]
    c_co = [arb(rho)] if desing else [pm, ph]
    K = N + M + Mg
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  {stage} {form} [{a0!r}, {a1!r}]  M={M} Mg={Mg} N={N} "
        f"K={K} dx={dx} dg={dg} dB={dB}")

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
    iL = nP + nR                                   # the row of ell and the column of lam

    def S_range(lo, hi):
        """The modes of the classes P and R with lo <= k <= hi (all the products below map these into
        themselves, so only they occur as rows, columns and inner modes)."""
        k, t = ob.layout(lo, hi)
        keep = in_cls(k, t, clsP) | in_cls(k, t, clsR)
        return k[keep], t[keep]

    colsF_ord = np.argsort(np.where(posF >= 0, posF, n))[:nP + nR]
    unknowns = (kF[colsF_ord], tF[colsF_ord])          # the modes of the unknowns, in the order of T11
    assert (posF[colsF_ord] == np.arange(nP + nR)).all()

    # ---------------------------------------------------------------- residual, eps, gamma (coefficients)
    Pt, Rt, Gt = ChebTrig.from_arrays(Pc), ChebTrig.from_arrays(Rc), ChebTrig.from_arrays(Gc)
    Lt = ChebTrig.scalar(Lc)
    St = ChebTrig.scalar(s_co)
    DP, DR = Pt.dabs(), Rt.dabs()
    A = DP * Lt - Pt - Pt * DP - (Pt * Pt).dabs() * arb(0.5)
    if hasR:
        Q = Rt * DR * arb(-2) - (Rt * Rt).dabs()
        keepP = lambda k, t: bool(in_cls(np.array(k), np.array(t), clsP))  # noqa: E731
        keepR = lambda k, t: bool(in_cls(np.array(k), np.array(t), clsR))  # noqa: E731
        A = A + (St * St * arb(0.5)) * Q.project(keepP)
        Bq = DR * Lt - Rt - Rt * DP - Pt * DR - (Pt * Rt).dabs() + (St * arb(0.5)) * Q.project(keepR)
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
    # the row ell(p + r) - c: Chebyshev coefficients in ball arithmetic
    ellres = []
    for k in range(degv + 1):
        e = arb(0)
        if k <= dx:
            for i in np.nonzero(ellv)[0]:
                e += arb(float(ellv[i])) * arb(float(Pc[k, i] + Rc[k, i]))   # one of the two is zero
        if k < len(c_co):
            e -= c_co[k]
        m_, r_ = cheb.ball_to_mr(e)
        VFm[k, iL], VFr[k, iL] = m_, r_
        ellres.append(e)
    nvT = upper(nvT)
    nA = A.sup_norm("Y")
    nB_ = Bq.sup_norm("Y") if hasR else 0.0
    eps_g = (Gt * (Lt - Pt * arb(2)) - 1).sup_norm("Y")
    nP2 = (Gt * (DP + 1)).sup_norm("Y")
    nP3 = (Gt * Pt.deriv()).sup_norm("Y")
    eps_p = arb(eps_g) + (arb(nP2) + arb(nP3)) / (N + 1)
    if hasR:
        ngr = (Gt * Rt).sup_norm("Y")
        nQ2 = (Gt * DR).sup_norm("Y")
        nQ3 = (Gt * Rt.deriv()).sup_norm("Y")
        eps_off = 2 * arb(ngr) + (arb(nQ2) + arb(nQ3)) / (N + 1)
        f = arb(1) if hasP else arb(max(abs(a0), abs(a1)))
    else:
        eps_off, f = arb(0), arb(0)
    eps = upper(eps_p + f * eps_off)
    ng = Gt.sup_norm("Y")
    gamma = upper(4 * arb(ng))
    say(f"sup ||P-part||_Y <= {nA:.3e}  sup ||R-part||_Y <= {nB_:.3e}  sup ||v_T|| <= {nvT:.3e}  "
        f"eps_g <= {eps_g:.3e}  eps_p <= {upper(eps_p):.4f}  eps_off <= {upper(eps_off):.4f}  eps <= {eps:.4f}  "
        f"sup ||g|| <= {ng:.2f}  (deg v = {degv})")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11 and its blocks at a point t
    kwK = ob.kweight((0, K))
    kM_w = ob.kweight((0, M))

    def inputs(tb, mid_only=False):
        pm_, pr_ = cheb.eval_coeffs(Pc, tb)
        rm_, rr_ = cheb.eval_coeffs(Rc, tb)
        lm_, lr_ = cheb.eval_coeffs(Lc[:, None], tb)
        gm_, gr_ = cheb.eval_coeffs(Gc, tb)
        sb = s_co[0] + (s_co[1] * tb if len(s_co) > 1 else 0)
        sm_, sr_ = cheb.ball_to_mr(arb(sb))
        # the coefficients outside the classes are exactly zero for every t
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

    def Dof(x):
        D = kM_w * x
        D[0] = 0.0
        return D

    def make_block(inp):
        pm_, pr_ = inp["p"]
        rm_, rr_ = inp["r"]
        lm_, lr_ = inp["lam"]
        gm_, gr_ = inp["g"]
        sm_, sr_ = inp["s"]
        wm_, wr_ = inp["w"]
        Dp, Dr, Dw = Dof(pm_), Dof(rm_), Dof(wm_)

        def Wp(r_, c_):
            return ob.W_block_idx(gm_, pm_, Dp, lm_, r_, c_, S_range, gr=gr_, wr=pr_, lamr=lr_)

        def Om(r_, c_):
            return ob.W_block_idx(gm_, rm_, Dr, 0.0, r_, c_, S_range, gr=gr_, wr=rr_)

        def Xw(r_, c_):
            return ob.W_block_idx(gm_, wm_, Dw, lm_, r_, c_, S_range, gr=gr_, wr=wr_, lamr=lr_)

        def sXw(r_, c_):
            return mr_scale(sm_, sr_, *Xw(r_, c_))

        def block(rows, cols):
            """Rows and columns are lists of modes (k, t) of the classes."""
            if not hasR:
                return Wp(rows, cols)
            kr, tr = rows
            kc, tc = cols
            rowR, colR = in_cls(kr, tr, clsR), in_cls(kc, tc, clsR)
            Wm = np.zeros((len(kr), len(kc)))
            Wr = np.zeros((len(kr), len(kc)))
            # P columns: L_p in the rows of P, D^2F[., r] in the rows of R (Lambda^{-1} g L_r with lam = 0
            # there, whose term -h lies in P);  R columns: L_{p + s r} in the rows of R, s times it in P
            for rm, cm, fn in ((~rowR, ~colR, Wp), (rowR, ~colR, Om), (rowR, colR, Xw), (~rowR, colR, sXw)):
                if rm.any() and cm.any():
                    Xm_, Xr_ = fn((kr[rm], tr[rm]), (kc[cm], tc[cm]))
                    Wm[np.ix_(rm, cm)] = Xm_
                    Wr[np.ix_(rm, cm)] = Xr_
            return Wm, Wr

        # lam column: Lambda^{-1} g |D|(p + r), all modes <= K
        G = Trig.from_real(gm_, gr_)
        Pt_ = Trig.from_real(pm_, pr_)
        Rt_ = Trig.from_real(rm_, rr_)
        lm2, lr2 = (G * (Pt_.dabs() + Rt_.dabs())).to_mr(K)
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
        for i in np.where(mR if desing else mP)[0]:      # the row ell
            k, t = int(kF[i]), int(tF[i])
            if k <= M:
                T11m[iL, posF[i]] = ellv[k if t == 0 else M + k]
        if phase:
            Pm, Pr = ob.mult_block_mr(gm_, (0, N), (6, 6), fr=gr_)    # columns cos 6, sin 6 of M_g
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
        """Bmid (computed sum) and an operator-norm bound for B(t) - Bmid."""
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
    degT11 = dg + dx + (2 if (desing and hasR) else 0)
    nM = dB + degT11 + 1
    tj = cheb.nodes(nM)
    rec = dict(z=[], z2=[], nB=[], nT21=[], e21B=[], e12B=[])
    for j, tb in enumerate(tj):
        inp = inputs(tb)
        T11m, T11r, block, lam_col = assemble(inp)
        Bmid, beta, _ = B_at(tb)
        nT11 = float(mr.col_norms(T11m, T11r, wF, wF).max())
        Cm, Cr = mr.matmul(Bmid, None, T11m, T11r)
        Em, Er = mr.add(np.eye(n), np.zeros((n, n)), -Cm, Cr)
        del Cm, Cr
        z = (float(mr.col_norms(Em, Er, wF, wF).max()) + beta * nT11) * (1 + 1e-12)
        Cm, Cr = mr.matmul(T11m, T11r, Bmid, None)
        Em, Er = mr.add(np.eye(n), np.zeros((n, n)), -Cm, Cr)
        del Cm, Cr, T11m, T11r
        z2 = (float(mr.col_norms(Em, Er, wF, wF).max()) + beta * nT11) * (1 + 1e-12)
        del Em, Er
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
            f"||T21 B|| <= {e21B:.4f}  "
            f"||B T12|| <= {e12B:.4f}  (beta {beta:.1e})")
    # uniform bounds: I - B T11, I - T11 B, T21 B, B T12 have degree <= nM - 1, T21 degree <= degT11 and
    # B degree dB (nsw/cheb.py, (b) and (c))
    fac = dict(z=cheb.lebesgue(nM), z2=cheb.lebesgue(nM), e21B=cheb.lebesgue(nM), e12B=cheb.lebesgue(nM),
               nT21=cheb.uniform_factor(degT11, nM), nB=cheb.uniform_factor(dB, nM))
    sup = {key: upper(arb(fac[key]) * arb(max(v))) for key, v in rec.items()}
    sup["nB"] = min(sup["nB"], upper(arb(cheb.lebesgue(dB + 1)) * arb(nBmax)))
    LM = fac["z"]
    say(f"factors: Lebesgue {LM:.3f} with {nM} points, {fac['nT21']:.3f} for T21 (degree {degT11}), "
        f"{fac['nB']:.3f} for B (degree {dB})")
    say(f"uniform: z <= {sup['z']:.3e}  z' <= {sup['z2']:.3e}  "
        f"||B|| <= {sup['nB']:.4e}  "
        f"||T21|| <= {sup['nT21']:.3e}  ||T21 B|| <= {sup['e21B']:.4f}  ||B T12|| <= {sup['e12B']:.4f}")
    if not sup["z"] < 1:
        raise ArithmeticError("sup ||I - B T11|| is not < 1")

    # ---------------------------------------------------------------- ||B v_F|| at nV points
    nV = 3 * (dB + degv)                                  # B(t) v_F(t) has degree dB + degv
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
               rho=rho, M=M, Mg=Mg, N=N, K=K, dx=dx, dg=dg, dB=dB, nM=nM, nV=nV, kernel=mr.kernel_id(), eps_g=eps_g,
               eps_p=upper(eps_p), eps_off=upper(eps_off), eps=eps, norm_g=ng, norm_vT=nvT, nodes=rec,
               max_norm_Bm=nBmax)
    res.update(constants(sup["z"], sup["nB"], sup["nT21"], sup["e21B"], sup["e12B"], eps, supBv, nvT, gamma, say,
                         z2=sup["z2"]))
    if res["proved"]:
        res.update(checks(stage, form, Pc, Rc, Lc, s_co, M, res["r"], say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def constants(z, nB, nT21, e21B, e12B, eps, nBv, nvT, gamma, say, z2=None):
    """The constants of nsw/nk.py from uniform bounds, with ||T21 B v_F|| <= ||T21|| ||B v_F||.
    z >= ||I - B T11||, z2 >= ||I - T11 B||; the bound for ||T21 T11^{-1}|| is the smaller of
    ||T21 B|| + ||T21|| z ||B|| / (1 - z)  (T11^{-1} - B = ((B T11)^{-1} - I) B) and
    ||T21 B|| / (1 - z2)                     (T11^{-1} = B (T11 B)^{-1})."""
    A = lambda v: arb(float(v))  # noqa: E731
    one = arb(1)
    zb = A(z)
    b = A(nB) / (one - zb)
    e21p = A(upper(A(e21B) + A(nT21) * zb * A(nB) / (one - zb)))
    if z2 is not None and z2 < 1:
        e21p = A(min(upper(e21p), upper(A(e21B) / (one - A(z2)))))
    e12 = A(e12B) / (one - zb)
    sigma = A(max(1.0, upper(e21p))) * A(eps)
    out = dict(z=z, norm_B=nB, b=upper(b), norm_T21=nT21, e21p=upper(e21p), e12=upper(e12), sigma=upper(sigma),
               proved=False)
    if not sigma < 1:
        say(f"sigma <= {upper(sigma):.4f} is not < 1: no proof")
        return out
    s = one / (one - sigma)
    kappa = A(max(upper(b + (one + e12) * e21p * s), upper((one + e12) * s)))
    Tv = A(nBv) / (one - zb)
    T21Tv = A(nT21) * Tv
    xT = s * (A(nvT) + T21Tv)
    xF = Tv + e12 * xT
    eta = xF + xT
    kappa_u, eta_u = upper(kappa), upper(eta)
    h = A(kappa_u) * A(gamma) * A(eta_u)
    ok = bool(h < arb(0.5))
    out.update(kappa=kappa_u, eta=eta_u, gamma=gamma, h=upper(h), proved=ok)
    if ok:
        kg = A(kappa_u) * A(gamma)
        disc = (one - 2 * h).sqrt()
        out["r"] = upper((one - disc) / kg)
        out["r_unique"] = lower((one + disc) / kg)
    say("kappa <= %.4e  eta <= %.4e  gamma <= %.2f  h <= %.4f  %s" % (
        kappa_u, eta_u, gamma, out["h"], f"r <= {out['r']:.4e}, unique within {out['r_unique']:.4e}" if ok
        else "NOT PROVED"))
    return out


def w_coeffs(Pc, Rc, s_co, k_index):
    """Chebyshev coefficients (balls) in t of the coefficient k_index (real layout) of w = p + s r."""
    p = [arb(float(x)) for x in Pc[:, k_index]]
    r = [arb(float(x)) for x in Rc[:, k_index]]
    out = p + [arb(0)] * (len(r) + 1)
    out = out[:max(len(p), len(r) + len(s_co) - 1)]
    for i, ri in enumerate(r):
        for j, sj in enumerate(s_co):
            for k in (i + j, abs(i - j)):
                out[k] += ri * sj / 2
    return out


def checks(stage, form, Pc, Rc, Lc, s_co, M, r, say):
    """Properties of the solutions w(t) = p(t) + s(t) r(t) (desing) or p(t) (orig) for all t, with
    ||w(t) - wbar(t)||_X + |lam(t) - lambar(t)| <= r (|s| <= 1)."""
    out = {}
    rb = arb(r)
    # Chebyshev coefficients of wbar(t) as trigonometric polynomials
    Pt, Rt = ChebTrig.from_arrays(Pc), ChebTrig.from_arrays(Rc)
    Wt = Pt + ChebTrig.scalar(s_co) * Rt if form == "desing" else Pt
    Lt = ChebTrig.scalar(Lc)
    q = Lt - Wt * arb(2)
    gq = Wt.dabs() + 1
    # Markov: sup |d/dt sum_k f_k T_k| <= sum_k k^2 ||f_k||_Y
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
    out["min_1_plus_Dw_lower"] = mg
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(mg > r * (1 + 1e-12))
    say(f"for all t: min(lam - 2 wbar) >= {mq:.4e}, min(1 + |D| wbar) >= {mg:.4e}  (regular: {out['regular']}, "
        f"x' > 0: {out['graph']})")

    def coef_lower(idx, k):
        """Lower bound of min_t |coefficient idx of wbar(t)| minus r / k (the coefficient of w)."""
        return lower(arb(cheb.poly_lower_abs(w_coeffs(Pc, Rc, s_co, idx) if form == "desing"
                                             else [arb(float(x)) for x in Pc[:, idx]])) - rb / k)

    if stage == "p6b":
        a6 = coef_lower(6, 6)
        out["a6_lower"] = a6
        out["beta_zero"] = bool(a6 > 0)
        # non-symmetry: for each center u0 = m pi/6 a k with Im(c_k(w) e^{i k u0}) != 0 for all t
        pi = arb.pi()
        worst = np.inf
        detail = []
        for m in range(12):
            if form == "desing" and m in (0, 6):
                detail.append((m, "sine part s r != 0"))
                continue
            u0 = pi * m / 6
            best, bestk = -np.inf, None
            for k in range(1, 31):
                ak = w_coeffs(Pc, Rc, s_co, k) if form == "desing" else [arb(float(x)) for x in Pc[:, k]]
                bk = w_coeffs(Pc, Rc, s_co, M + k) if form == "desing" else [arb(float(x)) for x in Pc[:, M + k]]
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
        if form == "desing":
            out["nonsymmetric_for_s_nonzero"] = nonsym
        else:
            out["nonsymmetric"] = nonsym
        say(f"a_6 bounded away from 0 by {a6:.3e} (beta = 0: {out['beta_zero']}); asymmetry margin {worst:.3e} "
            f"(non-symmetric{' for s != 0' if form == 'desing' else ''}: {nonsym})")
    # nonzero coefficients for the minimal period
    nz = []
    for k in range(1, 13):
        lo = coef_lower(k, k)
        lo2 = coef_lower(M + k, k)
        if max(lo, lo2) > 0:
            nz.append(k)
    out["nonzero_modes_le_12"] = nz
    say(f"modes k <= 12 with a coefficient bounded away from zero for all t: {nz}")
    if form == "desing":
        # the modes of R in w = p + s r are s times those of r: nonzero for s != 0 where r's are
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
    if sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
