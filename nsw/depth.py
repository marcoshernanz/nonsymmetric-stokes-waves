"""The equation of Babenko on water of finite depth.

For the depth h of the conformal strip {-h < Im zeta < 0} (0 < h < inf) the surface of a periodic traveling
gravity wave on water of finite depth is described by the equation of Babenko with |D| replaced by the Fourier
multiplier K_h with the symbol

    sigma_k = |k| coth(|k| h)  (k != 0),   sigma_0 = 0,

    F_h(w, lam) = lam K_h w - w - w K_h w - K_h(w^2)/2 = 0.

The fluid lies between the flat bottom y = a_0(w) - h and the surface (u + C_h w(u), w(u)), where C_h is the
multiplier with the symbol -i coth(k h) (so that d/du C_h = K_h); lam is twice the constant of Bernoulli, and the
speed c of the wave relative to the mean horizontal velocity on the bottom satisfies
c^2 = (lam - 2w)((1 + K_h w)^2 + w'^2), which is constant on the surface.  As h -> inf, sigma_k -> |k| and c^2 = lam.

This module gives the symbol in ball arithmetic and as midpoint-radius doubles, the floating-point residual,
Jacobian and Newton method, and the midpoint-radius blocks of W = Lambda^{-1} M_g L for
    L = lam K_h - 1 - M_{K_h w} - M_w K_h - K_h M_w,
in the layout of opblocks.py.  The programs of the deep-water proofs are not changed.
"""
import numpy as np
from flint import arb

from . import mr
from . import numerics as nm
from . import opblocks as ob
from .trig import upper

U = mr.U


# ------------------------------------------------------------------------------------------------ the symbol
def sigma(k, h):
    """sigma_k = k coth(k h) as an arb ball (h an exact double)."""
    k = abs(int(k))
    if k == 0:
        return arb(0)
    kh = arb(k) * arb(h)
    return arb(k) * kh.cosh() / kh.sinh()


def tau_upper(n, h):
    """An upper bound (a double) for tau_n = sigma_n - n = 2n / (exp(2nh) - 1), which decreases in n >= 1."""
    return upper(arb(2 * n) / ((arb(2 * n) * arb(h)).exp() - 1))


def coth_upper(h):
    """coth(h) >= sigma_k / k for all k >= 1."""
    return upper(sigma(1, h))


def sigma_mr(K, h):
    """Midpoints (doubles) and radii of sigma_k for k = 0..K: |sigma_k - mid_k| <= rad_k."""
    mid = np.zeros(K + 1)
    rad = np.zeros(K + 1)
    for k in range(1, K + 1):
        s = sigma(k, h)
        m = float(s.mid())
        mid[k] = m
        rad[k] = upper(abs(s - arb(m)))
    return mid, rad


def ksym(T, h):
    """K_h f for a Trig f (ball arithmetic)."""
    cache = {}

    def fn(k, c):
        k = abs(k)
        if k not in cache:
            cache[k] = sigma(k, h)
        return c * cache[k]
    return T._mapk(fn)


# ------------------------------------------------------------------------------------------------ floating point
def kvec(N, h):
    """sigma_k for the real layout [a_0, a_1..a_N, b_1..b_N]."""
    k = nm.kvec(N)
    out = np.zeros_like(k)
    nz = k > 0
    out[nz] = k[nz] / np.tanh(k[nz] * h)
    return out


def K(x, h):
    return kvec(nm.nmodes(x), h) * x


def F(x, lam, h):
    """F_h(w, lam) truncated to the modes of x."""
    N = nm.nmodes(x)
    M = nm.grid_size(N)
    wg = nm.to_grid(x, M)
    p1 = nm.from_grid(wg * nm.to_grid(K(x, h), M), N)
    p2 = nm.from_grid(wg * wg, N)
    return lam * K(x, h) - x - p1 - 0.5 * K(p2, h)


def jacobian(x, lam, h):
    N = nm.nmodes(x)
    kk = kvec(N, h)
    Mw = nm.mult_matrix(x, N, N)
    MKw = nm.mult_matrix(K(x, h), N, N)
    J = -MKw - Mw * kk[None, :] - kk[:, None] * Mw
    J[np.arange(2 * N + 1), np.arange(2 * N + 1)] += lam * kk - 1.0
    return J


def newton(x, lam, h, tol=1e-14, maxit=30):
    """Solve F_h(w, lam) + beta sin(6u) = 0, b_6(w) = 0 at fixed lam for (w, beta)."""
    x = x.copy()
    N = nm.nmodes(x)
    n = 2 * N + 1
    beta = 0.0
    res = np.inf
    for _ in range(maxit):
        r = F(x, lam, h)
        r[N + 6] += beta
        res = np.abs(np.concatenate([r, [x[N + 6]]])).max()
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = jacobian(x, lam, h)
        A[N + 6, n] = 1.0
        A[n, N + 6] = 1.0
        dz = np.linalg.solve(A, -np.concatenate([r, [x[N + 6]]]))
        x += dz[:n]
        beta += dz[n]
        if np.abs(dz).max() < tol:
            break
    return x, beta, res


def bernoulli(x, lam, h, M=None):
    """(lam - 2w)((1 + K_h w)^2 + w'^2) on a grid of M points."""
    N = nm.nmodes(x)
    M = M or nm.grid_size(4 * N)
    w = nm.to_grid(x, M)
    return (lam - 2 * w) * ((1 + nm.to_grid(K(x, h), M)) ** 2 + nm.to_grid(nm.deriv(x), M) ** 2)


# ------------------------------------------------------------------------------------------------ blocks
def _scaled_abs(w, rad):
    """The real layout with the coefficients rad_k |a_k|, rad_k |b_k| (rounded up)."""
    M = ob.nmodes(w)
    out = np.zeros_like(w)
    out[1:M + 1] = rad[1:M + 1] * np.abs(w[1:M + 1])
    out[M + 1:] = rad[1:M + 1] * np.abs(w[M + 1:])
    return out * (1 + 2 * U) + mr.ETA


def L_block(w, Kw, lam, rows, cols, sig, sigr):
    """Midpoint-radius enclosure of the block (rows, cols) of L = lam K_h - 1 - M_{K_h w} - M_w K_h - K_h M_w.

    sig, sigr: midpoints and radii of sigma_k (k up to the largest mode of rows and cols); Kw: the coefficients
    sig_k a_k, sig_k b_k of w computed in binary64 (one rounding each).  An entry is computed as
      delta (lam sig_k - 1) - [M_{Kw}]_{kj} - (sig_k + sig_j) [M_w]_{kj}
    with at most 10 roundings, each of relative size u on a partial result of absolute value at most
    S = delta (|lam| sig_k + 1) + |M_{|Kw|}|_{kj} + (sig_k + sig_j) |M_{|w|}|_{kj}, so the rounding error is far
    below 16 u S (as in opblocks.L_block).  The true entry, with sigma_k instead of sig_k, differs from this one by
    at most delta |lam| sigr_k + [M_{sigr |w|}]^abs_{kj} + (sigr_k + sigr_j) [M_{|w|}]^abs_{kj}."""
    kr, tr = ob.layout(*rows)
    jc, tc = ob.layout(*cols)
    kk = sig[kr][:, None] + sig[jc][None, :]
    rr = sigr[kr][:, None] + sigr[jc][None, :]
    Mw_abs = ob.mult_block(w, rows, cols, absval=True)
    Lm = -ob.mult_block(Kw, rows, cols) - ob.mult_block(w, rows, cols) * kk
    S = ob.mult_block(Kw, rows, cols, absval=True) + Mw_abs * kk
    pos = {(int(k), int(t)): i for i, (k, t) in enumerate(zip(jc, tc))}
    diag = []
    for i, (k, t) in enumerate(zip(kr, tr)):
        j = pos.get((int(k), int(t)))
        if j is not None:
            Lm[i, j] += lam * sig[k] - 1.0
            S[i, j] += abs(lam) * sig[k] + 1.0
            diag.append((i, j, int(k)))
    Lr = (16 * U) * S + mr.ETA
    Lr = Lr + (Mw_abs * rr + ob.mult_block(_scaled_abs(w, sigr), rows, cols, absval=True)) * (1 + 8 * U)
    for i, j, k in diag:
        Lr[i, j] = (Lr[i, j] + abs(lam) * sigr[k]) * (1 + 8 * U)
    return Lm, Lr


def W_block(g, w, Kw, lam, rows, cols, sig, sigr):
    """Midpoint-radius enclosure of the block (rows, cols) of W = Lambda^{-1} M_g L (see opblocks.W_block)."""
    Mg, M = ob.nmodes(g), ob.nmodes(w)
    inner = (max(0, rows[0] - Mg, cols[0] - M), min(rows[1] + Mg, cols[1] + M))
    Gm, Gr = ob.mult_block_mr(g, rows, inner)
    Lm, Lr = L_block(w, Kw, lam, inner, cols, sig, sigr)
    Cm, Cr = mr.matmul(Gm, Gr, Lm, Lr)
    del Gm, Gr, Lm, Lr
    kw = ob.kweight(rows)[:, None]
    Wm = Cm / kw
    Wr = (Cr / kw) * (1 + 2 * U) + (1.01 * U) * np.abs(Wm) + mr.ETA
    mr.check_finite(Wm, Wr)
    return Wm, Wr


def Kw_float(x, sig):
    """The coefficients sig_k a_k, sig_k b_k of K_h w in binary64 (one rounding each)."""
    M = ob.nmodes(x)
    out = np.zeros_like(x)
    out[1:M + 1] = sig[1:M + 1] * x[1:M + 1]
    out[M + 1:] = sig[1:M + 1] * x[M + 1:]
    return out

