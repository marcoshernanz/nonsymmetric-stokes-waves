"""Floating-point numerics for Babenko's equation on 2pi-periodic functions (no symmetry assumed).

Babenko's equation for the elevation w(u) of a periodic traveling gravity wave on deep water in the
conformal variable u (period 2pi, g = 1, lam = c^2):

    F(w, lam) = lam |D| w - w - w |D| w - |D|(w^2)/2 = 0.

A real function is stored as the vector x = [a_0, a_1..a_N, b_1..b_N] of length 2N+1,

    w(u) = a_0 + sum_k a_k cos(k u) + b_k sin(k u).

The complex coefficients are c_0 = a_0, c_k = (a_k - i b_k)/2, c_{-k} = conj(c_k).
F is the L^2 gradient of the translation invariant functional
    J(w) = lam/2 <w, |D| w> - 1/2 <w, w> - 1/2 <w^2, |D| w>,
so <F(w), w'> = 0 for every w.
"""
import numpy as np


def nmodes(x):
    return (len(x) - 1) // 2


def to_complex(x):
    """Complex coefficients c_k, k = -N..N (index k + N)."""
    N = nmodes(x)
    a, b = x[1:N + 1], x[N + 1:]
    c = np.zeros(2 * N + 1, dtype=complex)
    c[N] = x[0]
    c[N + 1:] = (a - 1j * b) / 2
    c[:N] = ((a + 1j * b) / 2)[::-1]
    return c


def from_complex(c):
    N = (len(c) - 1) // 2
    x = np.zeros(2 * N + 1)
    x[0] = c[N].real
    x[1:N + 1] = 2 * c[N + 1:].real
    x[N + 1:] = -2 * c[N + 1:].imag
    return x


def pad(x, N):
    """Change the truncation of a real coefficient vector to N modes."""
    n = nmodes(x)
    y = np.zeros(2 * N + 1)
    m = min(n, N)
    y[0] = x[0]
    y[1:m + 1] = x[1:m + 1]
    y[N + 1:N + 1 + m] = x[n + 1:n + 1 + m]
    return y


def kvec(N):
    """|k| for the real layout [a_0, a_1..a_N, b_1..b_N]."""
    k = np.arange(1, N + 1, dtype=float)
    return np.concatenate([[0.0], k, k])


def Dabs(x):
    return kvec(nmodes(x)) * x


def deriv(x):
    """w' in the real layout: (a_k cos + b_k sin)' = k b_k cos - k a_k sin."""
    N = nmodes(x)
    k = np.arange(1, N + 1, dtype=float)
    y = np.zeros_like(x)
    y[1:N + 1] = k * x[N + 1:]
    y[N + 1:] = -k * x[1:N + 1]
    return y


def grid_size(N):
    M = 16
    while M < 4 * N + 4:
        M *= 2
    return M


def to_grid(x, M):
    N = nmodes(x)
    c = to_complex(x)
    f = np.zeros(M, dtype=complex)
    f[:N + 1] = c[N:]
    f[M - N:] = c[:N]
    return np.fft.ifft(f).real * M


def from_grid(g, N):
    M = len(g)
    f = np.fft.fft(g) / M
    c = np.concatenate([f[M - N:], f[:N + 1]])
    return from_complex(c)


def mul(x, y, N=None):
    """Product of two real trigonometric polynomials, truncated to N modes (default: those of x)."""
    if N is None:
        N = nmodes(x)
    M = grid_size(max(nmodes(x), nmodes(y), N))
    return from_grid(to_grid(x, M) * to_grid(y, M), N)


def F(x, lam):
    """Babenko residual truncated to the modes of x."""
    N = nmodes(x)
    M = grid_size(N)
    wg = to_grid(x, M)
    Dwg = to_grid(Dabs(x), M)
    p1 = from_grid(wg * Dwg, N)
    p2 = from_grid(wg * wg, N)
    return lam * Dabs(x) - x - p1 - 0.5 * Dabs(p2)


def F_full(x, lam):
    """Babenko residual on all modes up to 2N (for truncation error estimates)."""
    N = nmodes(x)
    X = pad(x, 2 * N)
    return F(X, lam)


def toeplitz_complex(c, N):
    """Matrix of v -> f v on modes -N..N, for f given by complex coefficients c (index k + n)."""
    n = (len(c) - 1) // 2
    k = np.arange(-N, N + 1)
    d = k[:, None] - k[None, :]
    T = np.zeros((2 * N + 1, 2 * N + 1), dtype=complex)
    mask = np.abs(d) <= n
    T[mask] = c[d[mask] + n]
    return T


_P_cache = {}


def basis(N):
    """P: real layout -> complex coefficients, and its inverse."""
    if N in _P_cache:
        return _P_cache[N]
    P = np.zeros((2 * N + 1, 2 * N + 1), dtype=complex)
    P[N, 0] = 1
    for k in range(1, N + 1):
        P[N + k, k] = 0.5
        P[N + k, N + k] = -0.5j
        P[N - k, k] = 0.5
        P[N - k, N + k] = 0.5j
    Pinv = np.zeros((2 * N + 1, 2 * N + 1), dtype=complex)
    Pinv[0, N] = 1
    for k in range(1, N + 1):
        Pinv[k, N + k] = 1
        Pinv[k, N - k] = 1
        Pinv[N + k, N + k] = 1j
        Pinv[N + k, N - k] = -1j
    _P_cache[N] = (P, Pinv)
    return P, Pinv


def mult_matrix(f, Nout, Nin):
    """Real matrix of v -> f v from the real layout with Nin modes to the real layout with Nout
    modes (f in the real layout, any number of modes; products are not truncated in f).

    With complex coefficients f_m (Re f_m = alpha_|m|/2, Im f_m = -sign(m) beta_|m|/2 for m != 0):
      cos_j -> a_k: Re(f_{k-j} + f_{k+j}),  b_k: -Im(f_{k-j} + f_{k+j}),
      sin_j -> a_k: Im(f_{k-j} - f_{k+j}),  b_k:  Re(f_{k-j} - f_{k+j}),
    for k >= 1 and j >= 0 (cos_0 is the constant 1); row a_0 is half of the formula for a_k at k = 0."""
    nf = nmodes(f)
    L = Nout + Nin + 1
    re = np.zeros(2 * L + 1)
    im = np.zeros(2 * L + 1)
    m = min(nf, L)
    re[L] = f[0]
    re[L + 1:L + 1 + m] = f[1:m + 1] / 2
    re[L - m:L] = (f[1:m + 1] / 2)[::-1]
    im[L + 1:L + 1 + m] = -f[nf + 1:nf + 1 + m] / 2
    im[L - m:L] = (f[nf + 1:nf + 1 + m] / 2)[::-1]
    k = np.arange(0, Nout + 1)[:, None]
    j = np.arange(0, Nin + 1)[None, :]
    dm = k - j + L
    dp = k + j + L
    A = np.zeros((2 * Nout + 1, 2 * Nin + 1))
    Rp, Rm = re[dm], re[dp]
    Ip, Im_ = im[dm], im[dp]
    # cosine columns (j = 0..Nin), rows a_0..a_Nout and b_1..b_Nout
    A[:Nout + 1, :Nin + 1] = Rp + Rm
    A[Nout + 1:, :Nin + 1] = -(Ip + Im_)[1:]
    # sine columns (j = 1..Nin)
    A[:Nout + 1, Nin + 1:] = (Ip - Im_)[:, 1:]
    A[Nout + 1:, Nin + 1:] = (Rp - Rm)[1:, 1:]
    A[0, :] /= 2
    return A


def jacobian(x, lam):
    """Real matrix of L v = lam|D|v - v - v|D|w - w|D|v - |D|(w v) on the truncation of x."""
    N = nmodes(x)
    kk = kvec(N)
    Mw = mult_matrix(x, N, N)
    MDw = mult_matrix(Dabs(x), N, N)
    J = -MDw - Mw * kk[None, :] - kk[:, None] * Mw
    J[np.arange(2 * N + 1), np.arange(2 * N + 1)] += lam * kk - 1.0
    return J


def even_idx(N):
    return np.arange(0, N + 1)


def odd_idx(N):
    return np.arange(N + 1, 2 * N + 1)


def residue_idx(N, ks, mod, parity="even"):
    """Indices in the real layout of cos (parity even) or sin (odd) modes k with k % mod in ks."""
    out = []
    if parity == "even":
        if 0 in ks:
            out.append(0)
        out += [k for k in range(1, N + 1) if k % mod in ks]
    else:
        out += [N + k for k in range(1, N + 1) if k % mod in ks]
    return np.array(out, dtype=int)


def crest_heights(x, ncrest, M=None):
    """Local maxima of w on a fine grid (refined by Newton on w'), sorted by position."""
    N = nmodes(x)
    if M is None:
        M = grid_size(4 * N)
    u = 2 * np.pi * np.arange(M) / M
    w = to_grid(x, M)
    idx = [i for i in range(M) if w[i] >= w[i - 1] and w[i] >= w[(i + 1) % M]]
    dx = deriv(x)
    d2x = deriv(dx)
    k = np.arange(1, N + 1)
    out = []
    for i in idx:
        t = u[i]
        for _ in range(30):
            d1 = np.sum(dx[1:N + 1] * np.cos(k * t) + dx[N + 1:] * np.sin(k * t))
            d2 = np.sum(d2x[1:N + 1] * np.cos(k * t) + d2x[N + 1:] * np.sin(k * t))
            t = t - d1 / d2
        val = x[0] + np.sum(x[1:N + 1] * np.cos(k * t) + x[N + 1:] * np.sin(k * t))
        out.append((t % (2 * np.pi), val))
    out.sort()
    return out
