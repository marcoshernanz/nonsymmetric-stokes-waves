"""Computer-assisted proofs of the three bifurcations of Zufiria's chain (P3, P36, P6b).

The desingularized system of nsw/desing.py (class DesingClasses) at s = 0, for a bifurcation from a curve
in an invariant class P (function p) into an invariant class R (function r):
    A = F(p, lam)                              = 0   (modes of P)
    B = DF(p, lam) r  (+ beta sin(6u))         = 0   (modes of R)
    ell(r) = rho      (and b_6(r) = 0),
where DF(p, lam) r = lam|D|r - r - r|D|p - p|D|r - |D|(p r).  The cases:
    p3   P = cosines with k = 0 mod 6 (the Stokes wave of period pi/3),  R = cosines with k = 2, 4 mod 6;
    p36  P = cosines with k even (period pi),                             R = cosines with k odd;
    p6b  P = all cosines (even functions),                                R = all sines (odd functions),
         with the phase condition b_6(r) = 0 and the unfolding parameter beta.
Norm ||z|| = ||p||_X + ||r||_X + |lam| (+ |beta|).  Preconditioner A0 = diag(Lambda^{-1} M_g, 1[, 1]) with g in P
close to 1/(lam - 2 pbar).  Then T = A0 DH(zbar) maps (dp, dr, dlam, dbeta) to
    Lambda^{-1} g [L_p (dp + dr) + D^2F[dp, r] + dlam |D|(p + r) + dbeta sin 6u],  ell(dr),  b_6(dr),
where L_p = DF(p, lam), and the parts of the first component in P and in R are the two equations.
For a tail column j > N >= M the shift structure of the point proof gives
||(T - I) h_j|| <= j (eps_p + eps_off) for the basis functions h_j of P and R, with
    eps_p   = ||g (lam - 2p) - 1||_Y + (||g (1 + |D|p)||_Y + ||g p'||_Y) / (N + 1),
    eps_off = 2 ||g r||_Y + (||g |D|r||_Y + ||g r'||_Y) / (N + 1),
since D^2F[cos(j u), r] = cos(j u) (-2 j r - |D|r) - sin(j u) r' for j > M (and the same with sin(j u)
and +cos(j u) r').  H is quadratic in (p, r, lam), and ||A0 (DH(z) - DH(zbar))|| <= 4 ||g||_Y ||z - zbar||.

Usage:
  python -m nsw.verify_bif prepare kind chain.npz N Mg rho out.npz     (floating point)
  python -m nsw.verify_bif prove bif.npz N out.json                    (rigorous)
"""
import json
import sys
import time

import numpy as np
from flint import arb

from . import mr
from . import nk
from . import opblocks as ob
from .trig import Trig, lower, upper
from .verify_point import trig_min

U = mr.U

CASES = {
    "p3": (("cos", 6, (0,)), ("cos", 6, (2, 4)), False),
    "p36": (("cos", 2, (0,)), ("cos", 2, (1,)), False),
    "p6b": (("cos", 1, (0,)), ("sin", 1, (0,)), True),
}


def in_class(k, t, cls):
    kind, mod, res = cls
    code = 0 if kind == "cos" else 1
    return (t == code) & np.isin(k % mod, res)


def prepare(kind, chain, N, Mg, rho, out):
    from . import numerics as nm
    from .desing import DesingClasses, class_indices
    clsP, clsR, phase = CASES[kind]
    d6 = np.load(chain)
    x, lam0, v = {"p3": ("x3", "lam3", "phi3"), "p36": ("x36", "lam36", "psi36"),
                  "p6b": ("x6b", "lam6b", "chi6b")}[kind]
    x, lam0, v = nm.pad(d6[x], N), float(d6[lam0]), nm.pad(d6[v], N)
    if phase:                      # the kernel vector with b_6 = 0 (add a multiple of x')
        dw = nm.deriv(x)
        v = v - v[N + 6] / dw[N + 6] * dw
    R = class_indices(N, clsR)
    ell = v[R] / (v[R] @ v[R])
    v = v * rho / (ell @ v[R])
    D = DesingClasses(N, clsP, clsR, ell, rho, phase)
    z, res = D.newton(D.pack(x, v, lam0, 0.0), 0.0)
    p, r, lam, beta = D.split(z)
    if phase:
        r[N + 6] = 0.0
    wg = nm.to_grid(p, nm.grid_size(max(N, Mg) * 4))
    g = nm.from_grid(1.0 / (lam - 2 * wg), Mg)
    gP = np.zeros_like(g)
    Pg = class_indices(Mg, clsP)
    gP[Pg] = g[Pg]                  # g has the symmetry of p
    ellfull = np.zeros(2 * N + 1)
    ellfull[R] = ell
    np.savez(out, kind=kind, p=p, r=r, lam=lam, g=gP, ell=ellfull, rho=rho)
    print(f"prepared {out}: {kind} N={N} Mg={Mg} rho={rho} c={np.sqrt(lam):.12f} residual {res:.1e} beta {beta:.1e}")


def prove(path, N, out, chunk=400):
    t0 = time.time()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    kind = str(d["kind"])
    clsP, clsR, phase = CASES[kind]
    p, r, lam, g, ellv, rho = d["p"], d["r"], float(d["lam"]), d["g"], d["ell"], float(d["rho"])
    M, Mg = ob.nmodes(p), ob.nmodes(g)
    assert ob.nmodes(r) == M and ob.nmodes(ellv) == M and N >= M and Mg + 6 <= N
    kM, tM = ob.layout(0, M)
    kg, tg = ob.layout(0, Mg)
    assert not p[~in_class(kM, tM, clsP)].any() and not r[~in_class(kM, tM, clsR)].any()
    assert not ellv[~in_class(kM, tM, clsR)].any() and not g[~in_class(kg, tg, clsP)].any()
    if phase:
        assert r[M + 6] == 0.0
    K = N + M + Mg
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  {kind}  M={M} Mg={Mg} N={N} K={K} lam={lam!r} rho={rho!r}")

    # finite unknowns: the modes <= N of P, then of R, then lam (and beta)
    kF, tF = ob.layout(0, N)
    mP, mR = in_class(kF, tF, clsP), in_class(kF, tF, clsR)
    nP, nR = int(mP.sum()), int(mR.sum())
    posF = -np.ones(len(kF), dtype=int)
    posF[mP] = np.arange(nP)
    posF[mR] = nP + np.arange(nR)
    n = nP + nR + 1 + int(phase)
    kwF = ob.kweight((0, N))
    wF = np.ones(n)
    wF[posF[posF >= 0]] = kwF[posF >= 0]

    def select(rows):
        """Positions in the block layout of rows of the modes of P and R, and their classes."""
        k, t = ob.layout(*rows)
        keep = in_class(k, t, clsP) | in_class(k, t, clsR)
        return np.where(keep)[0], in_class(k, t, clsR)[keep]

    # ---------------------------------------------------------------- ball arithmetic
    Pt, Rt, G = Trig.from_real(p), Trig.from_real(r), Trig.from_real(g)
    lamb = arb(lam)
    DP, DR = Pt.dabs(), Rt.dabs()
    A = DP * lamb - Pt - Pt * DP - (Pt * Pt).dabs() * arb(0.5)
    Bq = DR * lamb - Rt - Rt * DP - Pt * DR - (Pt * Rt).dabs()
    gA, gB = G * A, G * Bq
    am, ar = gA.to_mr(N)
    bm, br = gB.to_mr(N)
    vm = np.where(mR, bm, am)                     # the part of g A in P and the part of g B in R
    vr = np.where(mR, br, ar)
    vm, vr = vm / kwF, (vr / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(vm / kwF) + mr.ETA
    vF_m = np.zeros(n)
    vF_r = np.zeros(n)
    vF_m[posF[posF >= 0]] = vm[posF >= 0]
    vF_r[posF[posF >= 0]] = vr[posF >= 0]
    ellres = arb(0)
    for i in np.nonzero(ellv)[0]:
        ellres += arb(float(ellv[i])) * arb(float(r[i]))
    ellres -= arb(rho)
    vF_r[nP + nR] = upper(abs(ellres))            # the row ell(r) - rho; b_6(r) = 0 exactly
    nvT = upper(arb(gA.norm("Y", kmin=N + 1)) + arb(gB.norm("Y", kmin=N + 1)))
    eps_g = (G * (Pt * (-2) + lamb) - 1).norm("Y")
    nP2 = (G * (DP + 1)).norm("Y")
    nP3 = (G * Pt.deriv()).norm("Y")
    ngr = (G * Rt).norm("Y")
    nQ2 = (G * DR).norm("Y")
    nQ3 = (G * Rt.deriv()).norm("Y")
    ng = G.norm("Y")
    eps_p = arb(eps_g) + (arb(nP2) + arb(nP3)) / (N + 1)
    eps_off = 2 * arb(ngr) + (arb(nQ2) + arb(nQ3)) / (N + 1)
    eps = upper(eps_p + eps_off)
    say(f"||A||_Y <= {A.norm('Y'):.3e}  ||B||_Y <= {Bq.norm('Y'):.3e}  |ell(r) - rho| <= {upper(abs(ellres)):.1e}  "
        f"||v_T|| <= {nvT:.3e}  eps_g <= {eps_g:.3e}  eps_p <= {upper(eps_p):.4f}  eps_off <= {upper(eps_off):.4f}  "
        f"||g|| <= {ng:.2f}")
    assert eps_g < 1

    # lam column: Lambda^{-1} g |D|(p + r), all modes <= K (the parts in P and R are the two equations)
    lm, lr = (G * (DP + DR)).to_mr(K)
    kwK = ob.kweight((0, K))
    lm, lr = lm / kwK, (lr / kwK) * (1 + 2 * U) + 1.01 * U * np.abs(lm / kwK) + mr.ETA

    def lam_col(rows):
        i = nk.index_in(rows, (0, K))
        return lm[i], lr[i]

    Dp = ob.kweight((0, M)) * p
    Dp[0] = 0.0
    Dr = ob.kweight((0, M)) * r
    Dr[0] = 0.0
    colsF, _ = select((0, N))                      # the finite columns in the block layout of (0, N)
    colsF_pos = posF[colsF]
    colsF_ord = colsF[np.argsort(colsF_pos)]       # the same columns in the order of the unknowns
    assert np.array_equal(posF[colsF_ord], np.arange(nP + nR))

    def block(rows, cols):
        """Enclosure of the (p, r) part of T on the block layouts of rows and cols."""
        Wm, Wr = ob.W_block(g, p, Dp, lam, rows, cols)
        Om, Or = ob.W_block(g, r, Dr, 0.0, rows, cols)
        kr, tr = ob.layout(*rows)
        kc, tc = ob.layout(*cols)
        mask = in_class(kr, tr, clsR)[:, None] & in_class(kc, tc, clsP)[None, :]   # D^2F[dp, r]
        assert not Wm[mask].any()                  # L_p does not map P into R
        Wm[mask] = Om[mask]
        Wr[mask] = (Wr[mask] + Or[mask]) * (1 + 2 * U)
        return Wm, Wr

    T11m = np.zeros((n, n))
    T11r = np.zeros((n, n))
    for rows in nk.chunks(0, N, chunk):
        Wm, Wr = block(rows, (0, N))
        rsel, _ = select(rows)
        rpos = posF[nk.index_in(rows, (0, N))[rsel]]
        T11m[np.ix_(rpos, colsF_pos)] = Wm[np.ix_(rsel, colsF)]
        T11r[np.ix_(rpos, colsF_pos)] = Wr[np.ix_(rsel, colsF)]
        cm, cr = lam_col(rows)
        T11m[rpos, nP + nR] = cm[rsel]
        T11r[rpos, nP + nR] = cr[rsel]
    for i in np.where(mR)[0]:                      # the row ell(r); ell is stored with M modes
        k, t = int(kF[i]), int(tF[i])
        if k <= M:
            T11m[nP + nR, posF[i]] = ellv[k if t == 0 else M + k]
    if phase:
        Pm, Pr = ob.mult_block_mr(g, (0, N), (6, 6))     # columns cos 6, sin 6 of M_g
        colm, colr = Pm[:, 1] / kwF, (Pr[:, 1] / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(Pm[:, 1] / kwF) + mr.ETA
        sel = posF >= 0
        T11m[posF[sel], nP + nR + 1] = colm[sel]
        T11r[posF[sel], nP + nR + 1] = colr[sel]
        T11m[nP + nR + 1, posF[N + 6]] = 1.0             # b_6(r): the sine mode 6 is at N + 6
    say(f"T11 assembled ({n} unknowns: {nP} in P, {nR} in R)")

    extra = 1 + int(phase)

    def t21_blocks():
        for rows in nk.chunks(N + 1, K, chunk):
            Wm, Wr = block(rows, (0, N))
            rsel, _ = select(rows)
            cm, cr = lam_col(rows)
            z0 = np.zeros((len(rsel), extra - 1))
            yield (np.hstack([Wm[np.ix_(rsel, colsF_ord)], cm[rsel][:, None], z0]),
                   np.hstack([Wr[np.ix_(rsel, colsF_ord)], cr[rsel][:, None], z0]), ob.kweight(rows)[rsel])

    def t12_blocks():
        for cols in nk.chunks(N + 1, K, chunk):
            Wm, Wr = block((0, N), cols)
            csel, _ = select(cols)
            z0 = np.zeros((extra, len(csel)))
            yield (np.vstack([Wm[np.ix_(colsF_ord, csel)], z0]), np.vstack([Wr[np.ix_(colsF_ord, csel)], z0]),
                   ob.kweight(cols)[csel])

    bounds = nk.block_bounds(T11m, T11r, wF, vF_m, vF_r, t21_blocks(), t12_blocks(), nvT, eps, ng, say)
    del T11m, T11r
    res = dict(input=path, input_sha256=nk.sha256(path), kind=kind, M=M, Mg=Mg, N=N, K=K, lam=lam, rho=rho,
               kernel=mr.kernel_id(), eps_g=eps_g, eps_p=upper(eps_p), eps_off=upper(eps_off), eps=eps, norm_g=ng,
               norm_vT=nvT)
    res.update(bounds)
    if res["proved"]:
        res.update(checks(kind, p, lam, res["r"], say))
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(kind, p, lam, r, say):
    """Consequences for the zero (p, r, lam[, beta]) within distance r of (pbar, rbar, lam[, 0])."""
    M = ob.nmodes(p)
    out = {}
    if kind == "p6b":
        # beta = 0: <A, r'> + <B, p'> = 0 for all (p, r), so beta <sin 6u, p'> = -6 pi beta a_6(p) = 0.
        out["a6"] = float(p[6])
        out["beta_zero"] = bool(arb(abs(float(p[6]))) > arb(r) / 6)
        # a_1(p) != 0: the waves p + t r are not symmetric about u0 = m pi/6, m != 0, 6, for small t.
        out["a1_lower"] = lower(arb(abs(float(p[1]))) - arb(r))
        out["a1_nonzero"] = bool(out["a1_lower"] > 0)
        say(f"a_6(p) = {p[6]:.4e} (beta = 0: {out['beta_zero']});  |a_1(p)| >= {out['a1_lower']:.4e}")
    if kind == "p36":
        # p is not of period pi/3: a coefficient with k = 2, 4 mod 6 is nonzero (|a_k - abar_k| <= r/k)
        ks = [k for k in range(1, M + 1) if k % 6 in (2, 4)]
        k = max(ks, key=lambda k: abs(p[k]) * k)
        out["k_not_pi3"] = k
        out["ak_lower"] = lower(arb(abs(float(p[k]))) - arb(r) / k)
        out["not_period_pi3"] = bool(out["ak_lower"] > 0)
        say(f"|a_{k}(p)| >= {out['ak_lower']:.4e} (p is not of period pi/3: {out['not_period_pi3']})")
    P = Trig.from_real(p)
    mq = trig_min(P * (-2) + arb(lam), 2 ** 17)
    mp = trig_min(P.dabs() + 1, 2 ** 17)
    out["min_lam_minus_2p_lower"] = mq
    out["min_1_plus_Dp_lower"] = mp
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(mp > r * (1 + 1e-12))
    say(f"min(lam - 2 pbar) >= {mq:.4e}, min(1 + |D| pbar) >= {mp:.4e}  (regular: {out['regular']}, "
        f"x' > 0: {out['graph']})")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), sys.argv[7])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
