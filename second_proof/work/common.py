"""Common rigorous routines (Arb ball arithmetic through python-flint).

Real 2*pi-periodic trigonometric polynomials are stored as complex Laurent
polynomials  f(u) = sum_{k=-d}^{d} c_k e^{iku},  held in an acb_poly whose
coefficient of index k+d is c_k.  All arithmetic on them is ball arithmetic.
"""
import hashlib
import os
import sys
import numpy as np
from flint import arb, acb, acb_poly, arb_mat, ctx, fmpq

if not __debug__ or sys.flags.optimize:
    raise SystemExit('these programs are not run with python -O')

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(HERE, '..', 'input')
PROGRAMS = ('common.py', 'prove_linear.py', 'prove_point.py', 'refine.py')
INPUTS = ('w1.txt', 'w1.npz')


def check(cond, msg):
    """Every inequality of the proof is tested here; a failure stops the program in every mode of Python."""
    if not cond:
        raise RuntimeError('check failed: ' + str(msg))


def sha256_file(fn):
    with open(fn, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def sha256_array(A):
    return hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest()


def record():
    """SHA-256 of the programs and of the input files, as they are now."""
    return {'code_sha256': {f: sha256_file(os.path.join(HERE, f)) for f in PROGRAMS},
            'input_sha256': {f: sha256_file(os.path.join(INPUT, f)) for f in INPUTS}}


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_w1():
    """a_k, b_k (k = 0..3000) and lambda_1 as exact doubles, read from the
    hexadecimal text file and compared with the npz file."""
    lines = [l for l in open(os.path.join(INPUT, 'w1.txt')).read().split('\n') if l.strip()]
    check(lines[0].startswith('#'), "lines[0].startswith('#')")
    lam = float.fromhex(lines[1].split()[0])
    check(lines[2].startswith('#'), "lines[2].startswith('#')")
    a = []; b = []
    for i, l in enumerate(lines[3:]):
        k, ah, bh = l.split()
        check(int(k) == i, 'int(k) == i')
        a.append(float.fromhex(ah)); b.append(float.fromhex(bh))
    d = np.load(os.path.join(INPUT, 'w1.npz'))
    check(len(a) == 3001 and len(d['a']) == 3001 and len(d['b']) == 3001, "len(a) == 3001 and len(d['a']) == 3001 and len(d['b']) == 3001")
    check(all(float(x) == y for x, y in zip(d['a'], a)), "all(float(x) == y for x, y in zip(d['a'], a))")
    check(all(float(x) == y for x, y in zip(d['b'], b)), "all(float(x) == y for x, y in zip(d['b'], b))")
    check(float(d['lam']) == lam and b[0] == 0.0, "float(d['lam']) == lam and b[0] == 0.0")
    check(repr(lam) == '0.19582586464193408', "repr(lam) == '0.19582586464193408'")
    return a, b, lam


# ----------------------------------------------------------------------------
# exact transport of upper bounds
# ----------------------------------------------------------------------------
def up(x):
    """exact upper end point of a ball, as an exact arb"""
    return x.upper()


def lo(x):
    return x.lower()


def ex(x):
    """exact arb -> [mantissa, exponent] strings"""
    check(x.rad() == 0, 'x.rad() == 0')
    m, e = x.man_exp()
    return [str(int(m)), str(int(e))]


def unex(p):
    m, e = int(p[0]), int(p[1])
    old = ctx.prec
    ctx.prec = max(old, abs(m).bit_length() + 8)
    v = arb(m) * (arb(2) ** e)
    ctx.prec = old
    check(v.rad() == 0, 'v.rad() == 0')
    return v


def fl_up(x):
    """a double that is >= the upper end of the ball (for printing only)"""
    f = float(x.upper())
    while not (arb(f) >= x.upper()):
        f = np.nextafter(f, np.inf)
    return float(f)


def fl_lo(x):
    f = float(x.lower())
    while not (arb(f) <= x.lower()):
        f = np.nextafter(f, -np.inf)
    return float(f)


# ----------------------------------------------------------------------------
# Laurent polynomials
# ----------------------------------------------------------------------------
class Lau:
    __slots__ = ('p', 'd')

    def __init__(self, p, d):
        self.p = p
        self.d = d

    @staticmethod
    def from_ab(a, b):
        """real function a_0 + sum a_k cos(ku) + b_k sin(ku); c_k = (a_k - i b_k)/2"""
        d = len(a) - 1
        c = [None] * (2 * d + 1)
        c[d] = acb(a[0])
        for k in range(1, d + 1):
            ak = arb(a[k]); bk = arb(b[k])
            c[d + k] = acb(ak, -bk) / 2
            c[d - k] = acb(ak, bk) / 2
        return Lau(acb_poly(c), d)

    def coefs(self):
        c = self.p.coeffs()
        n = 2 * self.d + 1
        check(len(c) <= n, 'len(c) <= n')
        if len(c) < n:
            c = c + [acb(0)] * (n - len(c))
        return c

    def pad(self, d2):
        check(d2 >= self.d, 'd2 >= self.d')
        if d2 == self.d:
            return self
        return Lau(self.p.left_shift(d2 - self.d), d2)

    def __mul__(self, o):
        return Lau(self.p * o.p, self.d + o.d)

    def __add__(self, o):
        d = max(self.d, o.d)
        return Lau(self.pad(d).p + o.pad(d).p, d)

    def __sub__(self, o):
        d = max(self.d, o.d)
        return Lau(self.pad(d).p - o.pad(d).p, d)

    def scale(self, s):
        return Lau(self.p * s, self.d)

    def absD(self):
        """|D|: multiplier |k|"""
        c = self.coefs(); d = self.d
        return Lau(acb_poly([c[i] * abs(i - d) for i in range(2 * d + 1)]), d)

    def deriv(self):
        """d/du: multiplier i k"""
        c = self.coefs(); d = self.d
        return Lau(acb_poly([c[i] * acb(0, i - d) for i in range(2 * d + 1)]), d)

    def ab(self):
        """cosine and sine coefficients of a REAL function, read from the
        half k >= 0 of its Laurent coefficients: a_0 = Re c_0, a_k = 2 Re c_k,
        b_k = -2 Im c_k.  (Rigorous whenever the function represented is real.)"""
        c = self.coefs(); d = self.d
        a = [c[d].real] + [2 * c[d + k].real for k in range(1, d + 1)]
        b = [arb(0)] + [-2 * c[d + k].imag for k in range(1, d + 1)]
        return a, b


def const(x):
    return Lau(acb_poly([acb(x)]), 0)


def ynorm_ab(a, b, kmin=0):
    """sum_{k>=kmin} |a_k| + |b_k| as a ball"""
    s = arb(0)
    for k in range(kmin, len(a)):
        s += abs(a[k])
        if k >= 1:
            s += abs(b[k])
    return s


def xnorm_ab(a, b):
    s = abs(arb(a[0]))
    for k in range(1, len(a)):
        s += k * (abs(arb(a[k])) + abs(arb(b[k])))
    return s


def ynorm(f, kmin=0):
    a, b = f.ab()
    return ynorm_ab(a, b, kmin)


# ----------------------------------------------------------------------------
# the equation
# ----------------------------------------------------------------------------
def F_lau(W, lam):
    """F(w,lam) = lam|D|w - w - w|D|w - (1/2)|D|(w^2)"""
    DW = W.absD()
    return DW.scale(arb(lam)) - W - W * DW - (W * W).absD().scale(arb(0.5))


def L_lau(W, lam, K):
    """L_w k = lam|D|k - k - k|D|w - w|D|k - |D|(wk)   (direct transcription)"""
    DK = K.absD()
    return DK.scale(arb(lam)) - K - K * W.absD() - W * DK - (W * K).absD()


SIN6 = None


def sin6():
    """sin(6u) = (e^{6iu} - e^{-6iu})/(2i)"""
    c = [acb(0)] * 13
    c[12] = acb(0, -0.5)
    c[0] = acb(0, 0.5)
    return Lau(acb_poly(c), 6)


# ----------------------------------------------------------------------------
# columns of W = A DG(zbar) in the scaled coordinates
# ----------------------------------------------------------------------------
class Cols:
    """For j >= 0,  g * L(e^{iju}) = T_j(u) e^{iju}  with the Laurent polynomial
        T_j = j*(g q) - g p + g K_j,
        q = lam - 2w,  p = 1 + 2 sum_{m>0} m w_m e^{imu} (= 1 + |D|w - i w'),
        K_j = -2 sum_{m<-j} (|m|-j) w_m e^{imu}   (zero for j >= M).
    g L cos(ju) = Re(T_j e^{iju}),  g L sin(ju) = Im(T_j e^{iju})."""

    def __init__(self, a, b, lam, ga, gb):
        self.M = M = len(a) - 1
        self.Mg = Mg = len(ga) - 1
        self.D = M + Mg
        self.lam = lam
        self.Lw = Lau.from_ab(a, b)
        self.Lg = Lau.from_ab(ga, gb)
        self.Lq = const(arb(lam)) - self.Lw.scale(2)
        cw = self.Lw.coefs()
        cp = [acb(0)] * (2 * M + 1)
        cp[M] = acb(1)
        for m in range(1, M + 1):
            cp[M + m] = 2 * m * cw[M + m]
        self.Lp = Lau(acb_poly(cp), M)
        self.GQ = self.Lg * self.Lq
        self.GP = self.Lg * self.Lp
        self.wneg = [cw[M - n] for n in range(M + 1)]   # hat w_{-n}

    def T(self, j):
        """coefficients of T_j, index m + D for m = -D..D, and their real and
        imaginary parts"""
        M = self.M; D = self.D
        P = self.GQ.p * j - self.GP.p
        if j < M:
            c = [(-2 * (n - j)) * self.wneg[n] for n in range(M, j, -1)]  # index m+M with m=-n
            P = P + self.Lg.p * acb_poly(c)
        c = P.coeffs()
        if len(c) < 2 * D + 1:
            c = c + [acb(0)] * (2 * D + 1 - len(c))
        check(len(c) == 2 * D + 1, 'len(c) == 2 * D + 1')
        return [x.real for x in c], [x.imag for x in c]

    def real_columns(self, j, kmin, kmax):
        """Y-coefficients a_k, b_k for kmin <= k <= kmax of g L cos(ju) and of
        g L sin(ju), divided by max(j,1).  Returns (ca, cb, sa, sb), lists of arb.
        With x = coefficient of e^{iku} and y = coefficient of e^{-iku} in
        T_j e^{iju}:   cos: a = Re x + Re y, b = Im y - Im x ;
                       sin: a = Im x + Im y, b = Re x - Re y ;  k = 0: a = Re x resp. Im x."""
        re, im = self.T(j)
        D = self.D
        zero = arb(0)
        wj = max(j, 1)
        ca = []; cb = []; sa = []; sb = []
        n = 2 * D + 1
        for k in range(kmin, kmax + 1):
            ix = k - j + D
            iy = -k - j + D
            if 0 <= ix < n:
                xr = re[ix]; xi = im[ix]
            else:
                xr = zero; xi = zero
            if k == 0:
                ca.append(xr / wj); cb.append(zero); sa.append(xi / wj); sb.append(zero)
                continue
            if 0 <= iy < n:
                yr = re[iy]; yi = im[iy]
            else:
                yr = zero; yi = zero
            ca.append((xr + yr) / wj); cb.append((yi - xi) / wj)
            sa.append((xi + yi) / wj); sb.append((xr - yr) / wj)
        return ca, cb, sa, sb


def make_g(a, b, lam, Mg, G=1 << 16):
    """floating-point trigonometric polynomial g ~ 1/(lam - 2w) of degree Mg
    (no rigor needed: the proof only uses the stored doubles)"""
    M = len(a) - 1
    c = np.zeros(G // 2 + 1, dtype=complex)
    c[:M + 1] = (np.array(a) - 1j * np.array(b)) / 2
    c[0] = a[0]
    w = np.fft.irfft(c, G) * G
    cg = np.fft.rfft(1.0 / (lam - 2 * w)) / G
    ga = 2 * cg.real[:Mg + 1].copy(); gb = -2 * cg.imag[:Mg + 1].copy()
    ga[0] = cg.real[0]; gb[0] = 0.0
    return [float(x) for x in ga], [float(x) for x in gb]
