"""Checks of the formulas and of the code (ball arithmetic; not part of the proof).

1. F by Laurent products  vs  F by a rigorous DFT (pointwise products on a grid).
2. L_w k (direct transcription)  vs  (F(w+k) - F(w-k))/2   (exact identity, F quadratic).
3. Columns from the closed formula T_j  vs  g * L_w(cos ju), g * L_w(sin ju) by route 2.
4. Tail estimate: actual ||(W-I)h_j||_X / j  vs  the bound eps_j, for sample j > N.
5. Random double-precision FFT evaluation of F and L (third implementation).
"""
import sys, random, time
import numpy as np
from flint import arb, acb, acb_poly, ctx
from common import *

ctx.prec = 128
a, b, lam = load_w1()
M = 3000
Mg = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
ga, gb = make_g(a, b, lam, Mg)
C = Cols(a, b, lam, ga, gb)
W = C.Lw
random.seed(7)
rep = {}


def rand_trig(deg, decay=0.002):
    aa = [random.gauss(0, 1) * np.exp(-decay * k) for k in range(deg + 1)]
    bb = [0.0] + [random.gauss(0, 1) * np.exp(-decay * k) for k in range(1, deg + 1)]
    return aa, bb


def maxdiff(f1, f2):
    """max over coefficients of |mid difference|, and whether all balls overlap"""
    d = max(f1.d, f2.d)
    c1 = f1.pad(d).coefs(); c2 = f2.pad(d).coefs()
    md = 0.0; ok = True
    for x, y in zip(c1, c2):
        ok = ok and x.overlaps(y)
        md = max(md, float(abs((x - y).mid())))
    return md, ok


def F_dft(aa, bb, lam, G):
    """F through values on a grid of G points (rigorous DFT), G > 4*deg"""
    d = len(aa) - 1
    assert G > 4 * d + 2
    f = Lau.from_ab(aa, bb)
    c = f.coefs()

    def grid(cc, dd):
        v = [acb(0)] * G
        for k in range(-dd, dd + 1):
            v[k % G] = cc[k + dd]
        # values f(u_l) = sum_k c_k e^{+2 pi i k l/G}: inverse DFT times G
        return [x * G for x in acb.dft(v, inverse=True)]

    def coef(vals, dd):
        cc = acb.dft(vals)
        return Lau(acb_poly([cc[k % G] / G for k in range(-dd, dd + 1)]), dd)
    w = grid(c, d)
    Dw = grid(f.absD().coefs(), d)
    w2 = coef([x * x for x in w], 2 * d)
    wDw = coef([x * y for x, y in zip(w, Dw)], 2 * d)
    return f.absD().scale(arb(lam)) - f - wDw - w2.absD().scale(arb(0.5))


t0 = time.time()
# 1. F two ways, on the wave itself and on a random polynomial
F1 = F_lau(W, lam)
F2 = F_dft(a, b, lam, 1 << 14)
md, ok = maxdiff(F1, F2)
print('1. F(wbar): Laurent vs DFT   max |difference of midpoints| = %.3e, balls overlap: %s' % (md, ok))
rep['F_two_routes_wbar'] = (md, ok)
ra, rb = rand_trig(300)
md, ok = maxdiff(F_lau(Lau.from_ab(ra, rb), lam), F_dft(ra, rb, lam, 2048))
print('1. F(random deg 300): Laurent vs DFT   %.3e %s' % (md, ok))
a1, b1 = F1.ab()
print('   ||F(wbar)||_Y in', ynorm_ab(a1, b1), '  modes <= 3000:', ynorm_ab(a1[:3001], b1[:3001]), '  modes > 3000:', ynorm_ab(a1, b1, 3001))

# 2. L vs difference of F
for deg in (50, 3500):
    ka, kb = rand_trig(deg)
    K = Lau.from_ab(ka, kb)
    L1 = L_lau(W, lam, K)
    L2 = (F_lau(W + K, lam) - F_lau(W - K, lam)).scale(arb(0.5))
    md, ok = maxdiff(L1, L2)
    print('2. L_w k vs (F(w+k)-F(w-k))/2, deg k = %d:  %.3e %s' % (deg, md, ok))

# 3. columns
worst = 0.0; allok = True
for j in (0, 1, 2, 5, 6, 7, 100, 1499, 1500, 1501, 2999, 3000, 3001, 4000, 6500):
    kmax = j + C.D
    ca, cb, sa, sb = C.real_columns(j, 0, kmax)
    for kind in (0, 1):
        if j == 0 and kind == 1:
            continue
        aa = [0.0] * (j + 1); bb = [0.0] * (j + 1)
        if kind == 0:
            aa[j] = 1.0
        else:
            bb[j] = 1.0
        H = Lau.from_ab(aa, bb)
        R = C.Lg * L_lau(W, lam, H)
        ra_, rb_ = R.ab()
        wj = max(j, 1)
        xa, xb = (ca, cb) if kind == 0 else (sa, sb)
        assert len(ra_) == kmax + 1
        for k in range(kmax + 1):
            for u, v in ((xa[k], ra_[k] / wj), (xb[k], rb_[k] / wj)):
                allok = allok and u.overlaps(v)
                worst = max(worst, float(abs((u - v).mid())))
print('3. columns: closed formula vs direct, 15 values of j, all rows: max |diff| = %.3e, overlap: %s' % (worst, allok))
rep['columns'] = (worst, allok)

# 4. tail estimate
N = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
aw = [arb(x) for x in a]; bw = [arb(x) for x in b]
e0 = ynorm(C.GQ - const(1))
pr = const(1) + W.absD()
e1 = ynorm(C.Lg * pr)
e2 = ynorm(C.Lg * W.deriv())
gY = ynorm(C.Lg)


def rho(j):
    s = arb(0)
    for n in range(j + 1, M + 1):
        s += (n - j) * (abs(aw[n]) + abs(bw[n]))
    return s


worst_ratio = 0.0
for j in list(range(N + 1, N + 30)) + list(range(N + 30, 3 * M, 97)) + [M - 1, M, M + 1]:
    if j <= N:
        continue
    kmax = j + C.D
    ca, cb, sa, sb = C.real_columns(j, 0, kmax)
    bound = e0 + (e1 + e2 + gY * rho(j)) / j
    for kind, (xa, xb) in enumerate(((ca, cb), (sa, sb))):
        s = arb(0)
        for k in range(kmax + 1):
            ta = xa[k]; tb = xb[k]
            if k == j:
                if kind == 0:
                    ta = ta - 1
                else:
                    tb = tb - 1
            s += abs(ta) + abs(tb)
        # s = ||(W-I)h_j||_X / j in scaled coordinates (column divided by j)
        assert s.upper() <= bound.upper() or s.overlaps(bound), (j, kind, s, bound)
        worst_ratio = max(worst_ratio, float(s.mid()) / float(bound.mid()))
print('4. tail columns: largest ratio actual/bound over sampled j > N = %d : %.4f  (must be <= 1)' % (N, worst_ratio))
rep['tail_ratio'] = worst_ratio

# 5. floating-point FFT, third implementation
G = 1 << 15
def grid_f(aa, bb):
    c = np.zeros(G // 2 + 1, dtype=complex); n = len(aa)
    c[:n] = (np.array(aa, dtype=float) - 1j * np.array(bb, dtype=float)) / 2; c[0] = aa[0]
    return np.fft.irfft(c, G) * G
def absD_f(v):
    return np.fft.irfft(np.fft.rfft(v) * np.arange(G // 2 + 1), G)
w = grid_f(a, b)
ka, kb = rand_trig(400)
kk = grid_f(ka, kb)
Lf = lam * absD_f(kk) - kk - kk * absD_f(w) - w * absD_f(kk) - absD_f(w * kk)
La, Lb = L_lau(W, lam, Lau.from_ab(ka, kb)).ab()
Lg_ = grid_f([float(x.mid()) for x in La], [float(x.mid()) for x in Lb])
print('5. L_w k: Arb Laurent vs float FFT on a grid: max |diff| = %.3e (values up to %.1f)' % (np.abs(Lf - Lg_).max(), np.abs(Lf).max()))
print('time', time.time() - t0)
