"""Further checks (not part of the proof).

a. Bernoulli condition  (lam - 2w)((1+|D|w)^2 + w'^2) = lam  on a grid, for wbar_1
   and for the refined w* (an independent test of Eq. (1) as transcribed, against
   the physical problem).
b. <F(w), w'> = 0 and <sin 6u, w'> = -3 a_6 for random w.
c. ||D^2F[k,k']||_Y <= 3 ||k||_X ||k'||_X : all pairs of basis functions of degree <= 12
   and random trigonometric polynomials.
d. The assembled finite matrix against the direct operator: for a random vector y,
   x = B y (floating point), then W x by the direct transcription of L in ball
   arithmetic; the finite part must return y up to rounding of the float product.
"""
import sys, random
import numpy as np
from flint import arb, acb, acb_poly, ctx
from common import *

ctx.prec = 192
a, b, lam = load_w1()
M = 3000
random.seed(11)


def grid_vals(f, G):
    c = f.coefs(); d = f.d
    v = [acb(0)] * G
    for k in range(-d, d + 1):
        v[k % G] = v[k % G] + c[k + d]
    return [x.real for x in acb.dft(v)]


def bernoulli(aa, bb, name):
    W = Lau.from_ab(aa, bb)
    G = 1 << 14
    w = grid_vals(W, G); Dw = grid_vals(W.absD(), G); wp = grid_vals(W.deriv(), G)
    dev = 0.0
    for x, y, z in zip(w, Dw, wp):
        val = (arb(lam) - 2 * x) * ((1 + y) ** 2 + z ** 2) - arb(lam)
        dev = max(dev, float(abs(val).upper()))
    print('a. %s: max over %d grid points of |(lam-2w)((1+|D|w)^2+w\'^2) - lam| <= %.3e  (lam = %.6f)' % (name, G, dev, lam))


bernoulli(a, b, 'wbar_1')
try:
    da = []; db = []
    for l in open('d_refined_Ms4500.txt'):
        if l.startswith('#'):
            continue
        k, x, y = l.split(); da.append(float.fromhex(x)); db.append(float.fromhex(y))
    as_ = [arb(da[k]) + (arb(a[k]) if k <= M else 0) for k in range(len(da))]
    bs_ = [arb(db[k]) + (arb(b[k]) if k <= M else 0) for k in range(len(da))]
    bernoulli(as_, bs_, 'w* (refined)')
except FileNotFoundError:
    print('a. no refined centre found')


def rand_trig(deg, decay=0.05):
    aa = [random.gauss(0, 1) * np.exp(-decay * k) for k in range(deg + 1)]
    bb = [0.0] + [random.gauss(0, 1) * np.exp(-decay * k) for k in range(1, deg + 1)]
    return aa, bb


def mean(f):
    return f.coefs()[f.d].real


# b.
for t in range(3):
    ra, rb = rand_trig(60)
    W = Lau.from_ab(ra, rb)
    m1 = mean(F_lau(W, lam) * W.deriv())
    m2 = mean(sin6() * W.deriv()) + 3 * arb(ra[6])
    print('b. <F(w),w\'> = %.2e (terms of size ~ %.1f),  <sin6u,w\'> + 3a_6 = %.2e' % (float(m1.mid()), float(xnorm_ab(ra, rb).mid()) ** 3, float(m2.mid())))


# c.
def D2F(K1, K2):
    return (K1 * K2.absD() + K2 * K1.absD() + (K1 * K2).absD()).scale(-1)


def basis(kind, j):
    aa = [0.0] * (j + 1); bb = [0.0] * (j + 1)
    if kind == 0:
        aa[j] = 1.0
    else:
        bb[j] = 1.0
    return aa, bb


worst = 0.0
for j in range(0, 13):
    for l in range(0, 13):
        for k1 in (0, 1):
            for k2 in (0, 1):
                if (j == 0 and k1 == 1) or (l == 0 and k2 == 1):
                    continue
                f1 = basis(k1, j); f2 = basis(k2, l)
                r = float(ynorm(D2F(Lau.from_ab(*f1), Lau.from_ab(*f2))).mid()) / (max(j, 1) * max(l, 1))
                worst = max(worst, r)
print('c. basis functions of degree <= 12: max ||D2F[h,h\']||_Y/(||h||_X ||h\'||_X) = %.6f  (bound 3)' % worst)
worst = 0.0
for t in range(200):
    f1 = rand_trig(random.randint(1, 30), random.choice([0.0, 0.1, 1.0]))
    f2 = rand_trig(random.randint(1, 30), random.choice([0.0, 0.1, 1.0]))
    r = float(ynorm(D2F(Lau.from_ab(*f1), Lau.from_ab(*f2))).mid()) / float((xnorm_ab(*f1) * xnorm_ab(*f2)).mid())
    worst = max(worst, r)
print('c. 200 random pairs: max ratio = %.6f  (bound 3)' % worst)

# d.
if len(sys.argv) > 2:
    N = int(sys.argv[1]); Mg = int(sys.argv[2])
    B = np.load('B_N%d_Mg%d.npy' % (N, Mg))
    gd = np.load('g_Mg%d.npz' % Mg)
    C = Cols(a, b, lam, [float(x) for x in gd['ga']], [float(x) for x in gd['gb']])
    rng = np.random.default_rng(5)
    for t in range(2):
        y = rng.standard_normal(2 * N + 2)
        x = B @ y
        ka = [arb(float(x[0]))] + [arb(float(x[k])) / k for k in range(1, N + 1)]
        kb = [arb(0)] + [arb(float(x[N + k])) / k for k in range(1, N + 1)]
        R = C.Lg * (L_lau(C.Lw, lam, Lau.from_ab(ka, kb)) + sin6().scale(arb(float(x[2 * N + 1]))))
        ra, rb = R.ab()
        out = np.array([float(ra[k].mid()) for k in range(N + 1)] + [float(rb[k].mid()) for k in range(1, N + 1)] + [float(kb[6].mid())])
        print('d. N = %d: ||W11 (B y) - y||_1 / ||y||_1 = %.3e   (||B y||_1/||y||_1 = %.3e)' % (N, np.abs(out - y).sum() / np.abs(y).sum(), np.abs(x).sum() / np.abs(y).sum()))
