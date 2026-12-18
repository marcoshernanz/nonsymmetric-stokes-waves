"""Midpoint-radius enclosures of blocks of the preconditioned linearization W = Lambda^{-1} M_g L.

L = lam|D| - 1 - M_{|D|w} - M_w |D| - |D| M_w is the derivative of Babenko's operator at w (a real
trigonometric polynomial with M modes, exact doubles), M_f is multiplication by f, g is a real
trigonometric polynomial with Mg modes (exact doubles), and Lambda = diag(max(|k|, 1)).

Block layout of an interval of modes [m0, m1]: the cosine coefficients of the modes m0..m1, then the
sine coefficients of the modes max(m0, 1)..m1.  The real layout of numerics.py with N modes is the
block layout of [0, N].  An entry (k, j) of a block is the coefficient of the row's mode in the image
of the column's basis function (cos(j u) or sin(j u)).

Error model: entries are computed in binary64 by the explicit formulas below; every radius bounds
the rounding errors with a wide margin (see the comments), and the matrix product is mr.matmul.
"""
import numpy as np

from . import mr

U = mr.U


def nmodes(x):
    return (len(x) - 1) // 2


def layout(m0, m1):
    """Modes and types (0 = cos, 1 = sin) of the block layout of [m0, m1]."""
    kc = np.arange(m0, m1 + 1)
    ks = np.arange(max(m0, 1), m1 + 1)
    return np.concatenate([kc, ks]), np.concatenate([np.zeros(len(kc), int), np.ones(len(ks), int)])


def mult_block(f, rows, cols, absval=False):
    """Block (rows, cols) of the matrix of v -> f v.  With the complex coefficients f_m of f
    (Re f_m = a_|m|/2, Im f_m = -sign(m) b_|m|/2 for m != 0), for the row mode k and column mode j:
      cos_j -> a_k: Re f_{k-j} + Re f_{k+j},   b_k: -(Im f_{k-j} + Im f_{k+j}),
      sin_j -> a_k: Im f_{k-j} - Im f_{k+j},   b_k:  Re f_{k-j} - Re f_{k+j},
    and the row a_0 is half of the formula.  The halvings are exact (up to underflow), so a computed
    entry is one rounded sum or difference of two exact numbers.

    absval=True gives the same block with every term replaced by its absolute value and all signs +
    (an upper bound for the sum of the absolute values of the two terms, up to one rounding)."""
    nf = nmodes(f)
    r0, r1 = rows
    c0, c1 = cols
    Lb = max(nf, r1 + c1, c1 - r0) + 1
    re = np.zeros(2 * Lb + 1)
    im = np.zeros(2 * Lb + 1)
    re[Lb] = f[0]
    re[Lb + 1:Lb + 1 + nf] = f[1:nf + 1] / 2
    re[Lb - nf:Lb] = (f[1:nf + 1] / 2)[::-1]
    im[Lb + 1:Lb + 1 + nf] = -f[nf + 1:] / 2
    im[Lb - nf:Lb] = (f[nf + 1:] / 2)[::-1]
    if absval:
        re, im = np.abs(re), np.abs(im)
    kc = np.arange(r0, r1 + 1)
    ks = np.arange(max(r0, 1), r1 + 1)
    jc = np.arange(c0, c1 + 1)
    js = np.arange(max(c0, 1), c1 + 1)
    out = np.empty((len(kc) + len(ks), len(jc) + len(js)))
    for ki, ko, rt in ((kc, 0, 0), (ks, len(kc), 1)):
        for ji, jo, ct in ((jc, 0, 0), (js, len(jc), 1)):
            arr = re if rt == ct else im
            a = arr[ki[:, None] - ji[None, :] + Lb]
            b = arr[ki[:, None] + ji[None, :] + Lb]
            if absval:
                blk = a + b
            elif rt == 0 and ct == 0:
                blk = a + b
            elif rt == 1 and ct == 0:
                blk = -(a + b)
            else:
                blk = a - b
            out[ko:ko + len(ki), jo:jo + len(ji)] = blk
    if r0 == 0:
        out[0, :] /= 2
    return out


def mult_block_mr(f, rows, cols, fr=None):
    """Midpoint-radius enclosure of mult_block for f with exact doubles (fr None) or with
    coefficient radii fr.  A computed entry has error <= u (|t1| + |t2|) for its two terms t1, t2;
    the radius takes 1.01 u times the computed absolute block, plus the block of the radii."""
    Am = mult_block(f, rows, cols)
    Ar = (1.01 * U) * mult_block(f, rows, cols, absval=True)
    if fr is not None:
        Ar = Ar + mult_block(fr, rows, cols, absval=True) * (1 + 4 * U)
    return Am, Ar + mr.ETA


def L_block(w, Dw, lam, rows, cols, wr=None, lamr=0.0):
    """Midpoint-radius enclosure of the block (rows, cols) of
        L = lam|D| - 1 - M_{|D|w} - M_w|D| - |D|M_w.
    Dw is |D|w computed in binary64 (each coefficient k a_k with one rounding).  An entry is
      delta (lam |k| - 1) - [M_{Dw}]_{kj} - (|k| + |j|) [M_w]_{kj},
    computed with at most 8 roundings, each of relative size u on a partial result whose absolute
    value is at most S = delta (|lam| |k| + 1) + |M_{|Dw|}|_{kj} + (|k| + |j|) |M_{|w|}|_{kj}
    (the absolute blocks); together with the errors of Dw this is far below 16 u S.

    With radii wr of the coefficients of w and lamr of lam (the enclosed operator is then L for every
    w and lam in these balls), L is affine in (w, lam), and the deviation of an entry is at most
      delta |k| lamr + [M_{|D| wr}]^abs_{kj} + (|k| + |j|) [M_{wr}]^abs_{kj},
    where M^abs is mult_block with absval=True, which bounds |M_f| entrywise for every f whose
    coefficients are bounded by the radii (two terms of size at most r_m / 2 each)."""
    kr, tr = layout(*rows)
    jc, tc = layout(*cols)
    kk = kr[:, None] + jc[None, :]
    Lm = -mult_block(Dw, rows, cols) - mult_block(w, rows, cols) * kk
    S = mult_block(Dw, rows, cols, absval=True) + mult_block(w, rows, cols, absval=True) * kk
    # diagonal: same mode and same type
    pos = {(int(k), int(t)): i for i, (k, t) in enumerate(zip(jc, tc))}
    diag = []
    for i, (k, t) in enumerate(zip(kr, tr)):
        j = pos.get((int(k), int(t)))
        if j is not None:
            Lm[i, j] += lam * abs(int(k)) - 1.0
            S[i, j] += abs(lam) * abs(int(k)) + 1.0
            diag.append((i, j, abs(int(k))))
    Lr = (16 * U) * S + mr.ETA
    if wr is not None:
        Dwr = (kweight((0, nmodes(wr))) * wr) * (1 + 2 * U)
        Dwr[0] = 0.0
        Rw = mult_block(Dwr, rows, cols, absval=True) + mult_block(wr, rows, cols, absval=True) * kk
        Lr = Lr + Rw * (1 + 8 * U)
    if lamr:
        for i, j, k in diag:
            Lr[i, j] = (Lr[i, j] + lamr * k) * (1 + 8 * U)
    return Lm, Lr


def kweight(rows):
    """max(|k|, 1) on the block layout of rows (exact doubles)."""
    k, _ = layout(*rows)
    return np.maximum(k, 1).astype(float)


def W_block(g, w, Dw, lam, rows, cols, gr=None, wr=None, lamr=0.0):
    """Midpoint-radius enclosure of the block (rows, cols) of W = Lambda^{-1} M_g L, optionally for all
    g, w, lam in the balls with radii gr, wr, lamr about g, w, lam.

    Only the inner modes i with |k - i| <= Mg or k + i <= Mg (row k) and with L_{ij} != 0
    (|i - j| <= M or i + j <= M) contribute, which is the interval [max(0, r0 - Mg, c0 - M),
    min(r1 + Mg, c1 + M)]."""
    Mg, M = nmodes(g), nmodes(w)
    inner = (max(0, rows[0] - Mg, cols[0] - M), min(rows[1] + Mg, cols[1] + M))
    Gm, Gr = mult_block_mr(g, rows, inner, fr=gr)
    Lm, Lr = L_block(w, Dw, lam, inner, cols, wr=wr, lamr=lamr)
    Cm, Cr = mr.matmul(Gm, Gr, Lm, Lr)
    del Gm, Gr, Lm, Lr
    kw = kweight(rows)[:, None]
    Wm = Cm / kw
    Wr = (Cr / kw) * (1 + 2 * U) + (1.01 * U) * np.abs(Wm) + mr.ETA
    mr.check_finite(Wm, Wr)
    return Wm, Wr


# ------------------------------------------------------------------------------------------------
# The same blocks for explicit lists of modes and types (rows kr, tr; columns kc, tc), so that only the
# modes of an invariant class are computed.  The formulas and error bounds are those above, entry by
# entry.  W_block_idx sums over the given inner modes only, which is exact when the columns and the
# rows lie in a class S, w is in S, g is in a class that maps S into S, and the inner modes are all
# the modes of S in the interval of the docstring of W_block (L maps S into S and M_g maps S into S).


def mult_block_idx(f, kr, tr, kc, tc, absval=False):
    nf = nmodes(f)
    if len(kr) == 0 or len(kc) == 0:
        return np.zeros((len(kr), len(kc)))
    Lb = max(nf, int(kr.max() + kc.max()), int(kc.max() - kr.min())) + 1
    re = np.zeros(2 * Lb + 1)
    im = np.zeros(2 * Lb + 1)
    re[Lb] = f[0]
    re[Lb + 1:Lb + 1 + nf] = f[1:nf + 1] / 2
    re[Lb - nf:Lb] = (f[1:nf + 1] / 2)[::-1]
    im[Lb + 1:Lb + 1 + nf] = -f[nf + 1:] / 2
    im[Lb - nf:Lb] = (f[nf + 1:] / 2)[::-1]
    if absval:
        re, im = np.abs(re), np.abs(im)
    dm = kr[:, None] - kc[None, :] + Lb
    dp = kr[:, None] + kc[None, :] + Lb
    same = tr[:, None] == tc[None, :]
    a = np.where(same, re[dm], im[dm])
    b = np.where(same, re[dp], im[dp])
    if absval:
        out = a + b
    else:
        rt, ct = tr[:, None], tc[None, :]
        out = np.where(ct == 0, np.where(rt == 0, a + b, -(a + b)), a - b)
    out[(kr == 0) & (tr == 0), :] /= 2
    return out


def mult_block_mr_idx(f, kr, tr, kc, tc, fr=None):
    Am = mult_block_idx(f, kr, tr, kc, tc)
    Ar = (1.01 * U) * mult_block_idx(f, kr, tr, kc, tc, absval=True)
    if fr is not None:
        Ar = Ar + mult_block_idx(fr, kr, tr, kc, tc, absval=True) * (1 + 4 * U)
    return Am, Ar + mr.ETA


def L_block_idx(w, Dw, lam, kr, tr, kc, tc, wr=None, lamr=0.0):
    kk = kr[:, None] + kc[None, :]
    Lm = -mult_block_idx(Dw, kr, tr, kc, tc) - mult_block_idx(w, kr, tr, kc, tc) * kk
    S = mult_block_idx(Dw, kr, tr, kc, tc, absval=True) + mult_block_idx(w, kr, tr, kc, tc, absval=True) * kk
    pos = {(int(k), int(t)): j for j, (k, t) in enumerate(zip(kc, tc))}
    diag = []
    for i, (k, t) in enumerate(zip(kr, tr)):
        j = pos.get((int(k), int(t)))
        if j is not None:
            Lm[i, j] += lam * abs(int(k)) - 1.0
            S[i, j] += abs(lam) * abs(int(k)) + 1.0
            diag.append((i, j, abs(int(k))))
    Lr = (16 * U) * S + mr.ETA
    if wr is not None:
        Dwr = (kweight((0, nmodes(wr))) * wr) * (1 + 2 * U)
        Dwr[0] = 0.0
        Rw = mult_block_idx(Dwr, kr, tr, kc, tc, absval=True) + mult_block_idx(wr, kr, tr, kc, tc, absval=True) * kk
        Lr = Lr + Rw * (1 + 8 * U)
    if lamr:
        for i, j, k in diag:
            Lr[i, j] = (Lr[i, j] + lamr * k) * (1 + 8 * U)
    return Lm, Lr


def W_block_idx(g, w, Dw, lam, rows, cols, inner_of, gr=None, wr=None, lamr=0.0):
    """rows = (kr, tr), cols = (kc, tc); inner_of(lo, hi) returns the inner modes (ki, ti) of the class
    with lo <= k <= hi."""
    Mg, M = nmodes(g), nmodes(w)
    kr, tr = rows
    kc, tc = cols
    if len(kr) == 0 or len(kc) == 0:
        z = np.zeros((len(kr), len(kc)))
        return z, z + mr.ETA
    ki, ti = inner_of(max(0, int(kr.min()) - Mg, int(kc.min()) - M), int(min(kr.max() + Mg, kc.max() + M)))
    Gm, Gr = mult_block_mr_idx(g, kr, tr, ki, ti, fr=gr)
    Lm, Lr = L_block_idx(w, Dw, lam, ki, ti, kc, tc, wr=wr, lamr=lamr)
    Cm, Cr = mr.matmul(Gm, Gr, Lm, Lr)
    del Gm, Gr, Lm, Lr
    kw = np.maximum(kr, 1).astype(float)[:, None]
    Wm = Cm / kw
    Wr = (Cr / kw) * (1 + 2 * U) + (1.01 * U) * np.abs(Wm) + mr.ETA
    mr.check_finite(Wm, Wr)
    return Wm, Wr
