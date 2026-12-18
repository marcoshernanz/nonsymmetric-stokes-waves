"""Computer-assisted proof of a zero of the extended Babenko system near a numerical solution.

Unknowns z = (w, beta) in X x R, with ||w||_X = |a_0| + sum_k k (|a_k| + |b_k|) and ||z|| = ||w||_X + |beta|,
and the speed lam = c^2 fixed.  The system is

    G(w, beta) = ( F(w, lam) + beta sin(6u),  b_6(w) ),
    F(w, lam)  = lam |D| w - w - w |D| w - |D|(w^2)/2,

where b_6(w) is the coefficient of sin(6u).  Preconditioner A0 = diag(Lambda^{-1} M_g, 1) with
Lambda = diag(max(|k|, 1)) and g a trigonometric polynomial close to 1/(lam - 2 wbar);  T = A0 DG(zbar).

Block decomposition of X x R:  F = (modes <= N, beta),  T = (modes > N).  With
  E = I - B T11 (B a floating-point inverse of T11), z = ||E||,
  b    = ||T11^{-1}|| <= ||B|| / (1 - z),
  e21p = ||T21 T11^{-1}|| <= ||T21 B|| + ||T21|| z ||B|| / (1 - z),
  e12  = ||T11^{-1} T12|| <= ||B T12|| / (1 - z),
  eps  >= ||(T - I) h|| / ||h|| for h in the tail (columns j > N >= M):
          eps = ||g (lam - 2 wbar) - 1||_Y + (||g (1 + |D| wbar)||_Y + ||g wbar'||_Y) / (N + 1),
  sigma = max(1, e21p) eps < 1,  s = 1 / (1 - sigma),
  kappa = max(b + (1 + e12) e21p s, (1 + e12) s) >= ||T^{-1}||,
and for v = A0 G(zbar):
  x_T = s (||v_T|| + ||T21 T11^{-1} v_F||),  x_F = ||T11^{-1} v_F|| + e12 x_T,  eta = x_F + x_T >= ||T^{-1} v||.
Since F is quadratic, ||A0 (DG(z) - DG(zbar))|| <= gamma ||z - zbar|| with gamma = 4 ||g||_Y.
If h = kappa gamma eta < 1/2, the map z -> z - T^{-1} A0 G(z) is a contraction on the closed ball of
radius r = (1 - sqrt(1 - 2h)) / (kappa gamma) about zbar, and G has exactly one zero in the open ball
of radius (1 + sqrt(1 - 2h)) / (kappa gamma) (Newton-Kantorovich in the form of the radii polynomial
p(r) = kappa gamma r^2 / 2 - r + eta).  A0 is injective because ||g (lam - 2 wbar) - 1||_Y < 1.

Usage:
  python -m nsw.verify_point prepare samples.npz key M Mg out.npz    (floating point)
  python -m nsw.verify_point prove point.npz N out.json               (rigorous)
"""
import json
import sys
import time

import numpy as np
from flint import acb, arb

from . import mr
from . import nk
from . import opblocks as ob
from .trig import Trig, lower, upper

U = mr.U


def prepare(path, key, M, Mg, out):
    """Galerkin solution with M modes at the speed of the sample, b_6 = 0, and g with Mg modes."""
    from . import branch as br
    from . import numerics as nm
    d = np.load(path)
    x0, lam = d["x" + key], float(d["lam" + key])
    x = nm.pad(x0, M)
    e6 = np.zeros(2 * M + 1)
    e6[M + 6] = 1
    lc = np.zeros(2 * M + 1)
    x, lam2, beta, res = br.newton(x, lam, np.arange(2 * M + 1), [(e6, 0.0, 0.0), (lc, 1.0, lam)], psi=e6.copy())
    assert lam2 == lam
    x[M + 6] = 0.0
    wg = nm.to_grid(x, nm.grid_size(max(M, Mg) * 4))
    g = nm.from_grid(1.0 / (lam - 2 * wg), Mg)
    np.savez(out, x=x, lam=lam, g=g)
    print(f"prepared {out}: M={M} Mg={Mg} c={np.sqrt(lam):.12f} Galerkin residual {res:.1e} beta {beta:.1e}")


def prove(path, N, out, chunk=400):
    t0 = time.time()
    code0 = nk.code_record()
    log = []

    def say(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        log.append(line)

    d = np.load(path)
    x, lam, g = d["x"], float(d["lam"]), d["g"]
    M, Mg = ob.nmodes(x), ob.nmodes(g)
    K = N + M + Mg
    assert N >= M, "the tail bound needs N >= M"
    assert x[M + 6] == 0.0
    assert Mg + 6 <= N, "g sin(6u) must have no modes in the tail"
    assert M >= 60, "the checks read the modes up to 60"
    say(f"input {path} sha256 {nk.sha256(path)[:16]}  M={M} Mg={Mg} N={N} K={K} lam={lam!r}")

    # ---------------------------------------------------------------- ball arithmetic
    W = Trig.from_real(x)
    DW = W.dabs()
    Gt = Trig.from_real(g)
    lamb = arb(lam)
    Fw = W.dabs() * lamb - W - W * DW - (W * W).dabs() * arb(0.5)
    gF = Gt * Fw
    vF_m, vF_r = gF.to_mr(N)
    kwF = ob.kweight((0, N))
    vF_m, vF_r = vF_m / kwF, (vF_r / kwF) * (1 + 2 * U) + 1.01 * U * np.abs(vF_m / kwF) + mr.ETA
    vF_m = np.concatenate([vF_m, [0.0]])        # the component b_6(wbar) = 0 exactly
    vF_r = np.concatenate([vF_r, [0.0]])
    nvT = gF.norm("Y", kmin=N + 1)              # ||v_T||_X = sum_{k > N} |(g F)_k|
    eps_g = (Gt * (W * (-2) + lamb) - 1).norm("Y")
    nP2 = (Gt * (DW + 1)).norm("Y")
    nP3 = (Gt * W.deriv()).norm("Y")
    ng = Gt.norm("Y")
    nres = Fw.norm("Y")
    eps = upper(arb(eps_g) + (arb(nP2) + arb(nP3)) / (N + 1))
    say(f"||F(wbar)||_Y <= {nres:.3e}  ||v_T|| <= {nvT:.3e}  eps_g <= {eps_g:.3e}  ||P2|| <= {nP2:.2f}  "
        f"||P3|| <= {nP3:.2f}  eps <= {eps:.4f}  ||g|| <= {ng:.2f}")
    assert eps_g < 1

    # ---------------------------------------------------------------- T11
    Dw = ob.kweight((0, M)) * x                   # |D| wbar in binary64 (k a_k, one rounding each)
    Dw[0] = 0.0
    n = 2 * N + 2
    T11m = np.zeros((n, n))
    T11r = np.zeros((n, n))
    for rows in nk.chunks(0, N, chunk):
        Wm, Wr = ob.W_block(g, x, Dw, lam, rows, (0, N))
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
            Wm, Wr = ob.W_block(g, x, Dw, lam, rows, (0, N))
            Wm = np.hstack([Wm, np.zeros((Wm.shape[0], 1))])     # g sin(6u) has no modes > N
            Wr = np.hstack([Wr, np.zeros((Wr.shape[0], 1))])
            yield Wm, Wr, ob.kweight(rows)

    def t12_blocks():
        for cols in nk.chunks(N + 1, K, chunk):
            Wm, Wr = ob.W_block(g, x, Dw, lam, (0, N), cols)
            Wm = np.vstack([Wm, np.zeros((1, Wm.shape[1]))])     # the row of b_6 vanishes on the tail
            Wr = np.vstack([Wr, np.zeros((1, Wr.shape[1]))])
            yield Wm, Wr, ob.kweight(cols)

    bounds = nk.block_bounds(T11m, T11r, wF, vF_m, vF_r, t21_blocks(), t12_blocks(), nvT, eps, ng, say)
    del T11m, T11r
    res = dict(input=path, input_sha256=nk.sha256(path), M=M, Mg=Mg, N=N, K=K, lam=lam, kernel=mr.kernel_id(),
               eps_g=eps_g, normP2=nP2, normP3=nP3, eps=eps, norm_g=ng, norm_residual=nres, norm_vT=nvT)
    res.update(bounds)
    ok = res["proved"]
    if ok:
        res.update(checks(x, lam, res["r"], say))
    nk.finish(res, code0)
    res["log"] = log
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    return res


def checks(x, lam, r, say):
    """Consequences for the zero (w, beta) with ||w - wbar||_X + |beta| <= r."""
    M = ob.nmodes(x)
    out = {}
    # beta = 0: <F(w), w'> = 0 gives beta <sin 6u, w'> = -6 pi beta a_6(w) = 0, and |a_6(w) - a_6(wbar)| <= r/6.
    a6 = abs(x[6])
    out["a6"] = float(x[6])
    out["beta_zero"] = bool(arb(a6) > arb(r) / 6)
    # Non-symmetry: with b_6(w) = 0 and a_6(w) != 0 a center of symmetry u0 satisfies sin(6 u0) = 0.
    # w is even about u0 iff Im(c_k e^{i k u0}) = 0 for all k;  |c_k(w) - c_k(wbar)| <= r / (2k).
    pi = arb.pi()
    worst = None
    for m in range(12):
        u0 = pi * m / 6
        best = arb(0)
        for k in range(1, 61):
            ck = acb(arb(float(x[k])) / 2, -arb(float(x[M + k])) / 2)
            im = (ck * (acb(0, k * u0)).exp()).imag
            margin = abs(im) - arb(r) / (2 * k)
            if margin > best:
                best = margin
        lo = lower(best)
        worst = lo if worst is None else min(worst, lo)
    out["asymmetry_margin"] = worst
    out["nonsymmetric"] = bool(worst > 0)
    say(f"a_6 = {x[6]:.4e} (beta = 0: {out['beta_zero']}); min over the 12 centers of the asymmetry margin "
        f"{worst:.3e} (non-symmetric: {out['nonsymmetric']})")
    # minimal period 2 pi: c_1(w) != 0, with |c_1(w) - c_1(wbar)| <= r / 2
    c1 = acb(arb(float(x[1])) / 2, -arb(float(x[M + 1])) / 2)
    out["c1_abs_lower"] = lower(abs(c1))
    out["period_2pi"] = bool(abs(c1) > arb(r) / 2)
    say(f"|c_1(wbar)| >= {out['c1_abs_lower']:.4e} (minimal period 2 pi: {out['period_2pi']})")
    # lam - 2w > 0 and 1 + |D|w > 0 everywhere
    W = Trig.from_real(x)
    q = W * (-2) + arb(lam)
    p = W.dabs() + 1
    mq = trig_min(q, 2 ** 17)
    mp = trig_min(p, 2 ** 17)
    out["min_lam_minus_2w_lower"] = mq
    out["min_1_plus_Dw_lower"] = mp
    out["regular"] = bool(mq > 2 * r * (1 + 1e-12))
    out["graph"] = bool(mp > r * (1 + 1e-12))
    say(f"min(lam - 2 wbar) >= {mq:.4e}, min(1 + |D| wbar) >= {mp:.4e}  (regular: {out['regular']}, "
        f"x' > 0: {out['graph']})")
    return out


def trig_min(f, ngrid):
    """A lower bound for min over u of the real trigonometric polynomial f (a Trig): the values at the
    grid points u_i = 2 pi i / ngrid (ngrid > 2n, an inverse discrete Fourier transform in ball
    arithmetic), minus (pi / ngrid) ||f'||_Y."""
    n = f.n
    assert ngrid > 2 * n
    co = f.coeffs()
    v = [acb(0)] * ngrid
    for k in range(-n, n + 1):
        v[k % ngrid] = co[k + n]
    vals = acb.dft(v, inverse=True)            # (1/ngrid) sum_k c_k e^{2 pi i k i / ngrid}
    best = min(lower((c * ngrid).real) for c in vals)
    lip = f.deriv().norm("Y")
    return lower(arb(best) - arb.pi() / ngrid * arb(lip))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    elif sys.argv[1] == "prove":
        prove(sys.argv[2], int(sys.argv[3]), sys.argv[4])
