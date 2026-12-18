"""A better approximate solution w* = wbar_1 + d (no rigor needed here).

Usage: python refine.py N Mg Ms

Simplified Newton iteration z <- z - V A G(z) with V = diag(B, identity) in
multiprecision midpoints, on the modes up to Ms.  The correction d = w* - wbar_1
is rounded to doubles and written in hexadecimal to d_refined_Ms{Ms}.txt; the
proof (prove_point.py with this file) assumes nothing about how d was obtained.
"""
import sys, time
import numpy as np
from flint import arb, acb, ctx
from common import *

N = int(sys.argv[1]); Mg = int(sys.argv[2]); Ms = int(sys.argv[3])
ctx.prec = 192
a, b, lam = load_w1()
M = len(a) - 1
B = np.load('B_N%d_Mg%d.npy' % (N, Mg))
gd = np.load('g_Mg%d.npz' % Mg); ga = [float(x) for x in gd['ga']]; gb = [float(x) for x in gd['gb']]
C = Cols(a, b, lam, ga, gb)
as_ = [arb(a[k]) if k <= M else arb(0) for k in range(Ms + 1)]
bs_ = [arb(b[k]) if k <= M else arb(0) for k in range(Ms + 1)]
beta = arb(0)
s6 = sin6()
t0 = time.time()
prev = None
for it in range(80):
    Ws = Lau.from_ab(as_, bs_)
    Fs = F_lau(Ws, lam) + s6.scale(beta)
    va, vb = (C.Lg * Fs).ab()
    v1 = np.array([float(va[k].mid()) for k in range(N + 1)] + [float(vb[k].mid()) for k in range(1, N + 1)] + [float(bs_[6].mid())])
    x1 = -(B @ v1)
    upd = float(np.abs(x1).sum())
    for k in range(N + 1):
        as_[k] = (as_[k] + arb(float(x1[k])) / max(k, 1)).mid()
    for k in range(1, N + 1):
        bs_[k] = (bs_[k] + arb(float(x1[N + k])) / k).mid()
    beta = (beta + arb(float(x1[2 * N + 1]))).mid()
    for k in range(N + 1, Ms + 1):
        upd += abs(float(va[k].mid())) + abs(float(vb[k].mid()))
        as_[k] = (as_[k] - va[k] / k).mid()
        bs_[k] = (bs_[k] - vb[k] / k).mid()
    left = sum(abs(float(va[k].mid())) + abs(float(vb[k].mid())) for k in range(Ms + 1, len(va)))
    print('it %2d  |update| = %.3e   |residual beyond Ms| = %.3e   beta = %.3e   (%.0fs)' % (it, upd, left, float(beta.mid()), time.time() - t0), flush=True)
    if prev is not None and upd > 0.7 * prev and upd < 1e-3 * 1e-11:
        break
    if upd < 1e-34:
        break
    prev = upd
da = [float((as_[k] - (arb(a[k]) if k <= M else 0)).mid()) for k in range(Ms + 1)]
db = [float((bs_[k] - (arb(b[k]) if k <= M else 0)).mid()) for k in range(Ms + 1)]
print('b_6 of the iterate: %.3e (set to zero), beta: %.3e (set to zero)' % (db[6], float(beta.mid())))
db[6] = 0.0; db[0] = 0.0
fn = 'd_refined_Ms%d.txt' % Ms
with open(fn, 'w') as f:
    f.write('# d = w* - wbar_1: k  da_k (hex)  db_k (hex), k = 0..%d\n' % Ms)
    for k in range(Ms + 1):
        f.write('%d %s %s\n' % (k, float(da[k]).hex(), float(db[k]).hex()))
kk = np.arange(Ms + 1)
print('||d||_X ~ %.6e ; part on modes <= 3000: %.6e ; part on modes > 3000: %.6e' % (
    abs(da[0]) + np.sum(kk * (np.abs(da) + np.abs(db))), abs(da[0]) + np.sum((kk * (np.abs(da) + np.abs(db)))[:3001]), np.sum((kk * (np.abs(da) + np.abs(db)))[3001:])))
print('written', fn)
