"""The Newton-Kantorovich step, the regularity conditions, the asymmetry.

Usage:  python prove_point.py N Mg [dfile]

Needs linear_N{N}_Mg{Mg}.json and B_N{N}_Mg{Mg}.npy from prove_linear.py.
Without dfile the centre is zbar = (wbar_1, 0).  With dfile the residual is
taken at z* = (wbar_1 + d, 0), d the trigonometric polynomial with the double
coefficients of the file; the derivative stays frozen at zbar (report, Prop. NK).
Everything that enters an inequality is ball arithmetic.
"""
import sys, os, json, time
import numpy as np
from flint import arb, acb, acb_poly, arb_mat, ctx, fmpq
from common import *

N = int(sys.argv[1]); Mg = int(sys.argv[2])
dfile = sys.argv[3] if len(sys.argv) > 3 else None
dfile_sha = None if dfile is None else sha256_file(dfile)
PREC = 192
ctx.prec = PREC
ctx.threads = 2
tag = 'N%d_Mg%d' % (N, Mg)
name = tag + ('_direct' if dfile is None else '_refined')
t00 = time.time()
rec0 = record()                  # checksums of the programs and the input when the run starts
out = {}


def log(*s):
    print('[%7.1fs]' % (time.time() - t00), *s, flush=True)


a, b, lam = load_w1()
M = len(a) - 1
linfile = 'linear_%s.json' % tag
lin_sha = sha256_file(linfile)
lin = json.load(open(linfile))
check(lin.get('proved') is True, 'the bounds of the linear part are not proved')
check(lin['code_sha256'] == rec0['code_sha256'] and lin['input_sha256'] == rec0['input_sha256'],
      'the bounds of the linear part were computed by other programs or from other input')
B = np.load('B_%s.npy' % tag)
check(sha256_array(B) == lin['bhash'], 'not the matrix B of the linear part')
gfile = 'g_Mg%d.npz' % Mg
check(sha256_file(gfile) == lin['g_sha256'], 'not the preconditioner of the linear part')
gd = np.load(gfile); ga = [float(x) for x in gd['ga']]; gb = [float(x) for x in gd['gb']]
C = Cols(a, b, lam, ga, gb)
n = 2 * N + 2
eps = unex(lin['eps']); omega = unex(lin['omega']); normB = unex(lin['normB'])
n21 = unex(lin['n21']); e12B = unex(lin['e12B']); gY = unex(lin['gY'])
check(lin['N'] == N and lin['Mg'] == Mg and lin['M'] == M, "lin['N'] == N and lin['Mg'] == Mg and lin['M'] == M")
# gY is recomputed here as a cross-check of the stored value
check(ynorm(C.Lg) <= gY, 'ynorm(C.Lg) <= gY')

# ------------------------------------------------------------------ centre
aw = [arb(x) for x in a]; bw = [arb(x) for x in b]
if dfile is None:
    Ms = M
    da = [0.0] * (M + 1); db = [0.0] * (M + 1)
else:
    da = []; db = []
    for l in open(dfile):
        if l.startswith('#') or not l.strip():
            continue
        k, x, y = l.split()
        check(int(k) == len(da), 'int(k) == len(da)')
        da.append(float.fromhex(x)); db.append(float.fromhex(y))
    Ms = len(da) - 1
    check(Ms >= M, 'Ms >= M')
check(db[0] == 0.0 and db[6] == 0.0, 'the centre must satisfy b_6 = 0')
as_ = [arb(da[k]) + (aw[k] if k <= M else 0) for k in range(Ms + 1)]
bs_ = [arb(db[k]) + (bw[k] if k <= M else 0) for k in range(Ms + 1)]
delta = xnorm_ab(da, db)            # ||d||_X  (beta* = 0)
delta_up = up(delta); delta_lo = lo(delta)
log('centre: degree', Ms, ' ||d||_X >=', fl_lo(delta), ' and <=', fl_up(delta))

# ------------------------------------------------------------------ residual v = A G(z*)
Ws = Lau.from_ab(as_, bs_)
Fs = F_lau(Ws, lam)
fa, fb = Fs.ab()
normF = ynorm_ab(fa, fb)
gF = C.Lg * Fs
va, vb = gF.ab()
v1 = [va[k] for k in range(N + 1)] + [vb[k] for k in range(1, N + 1)] + [bs_[6]]
v2norm = ynorm_ab(va, vb, N + 1)
v1norm = sum(map(abs, v1), arb(0))
log('||F(w*)||_Y <=', fl_up(normF), ' ||v1|| <=', fl_up(v1norm), ' ||v2|| <=', fl_up(v2norm))

Bm = arb_mat(n, n)
for i in range(n):
    row = B[i].tolist()
    for jj in range(n):
        Bm[i, jj] = row[jj]
xh = (Bm * arb_mat(n, 1, v1)).entries()
Bv1 = sum(map(abs, xh), arb(0))
log('||B v1|| <=', fl_up(Bv1))

# W applied to xh (as an element of the finite space): tail part = W21 B v1
ka = [xh[0]] + [xh[k] / k for k in range(1, N + 1)]
kb = [arb(0)] + [xh[N + k] / k for k in range(1, N + 1)]
betah = xh[2 * N + 1]
Kh = Lau.from_ab(ka, kb)
R = C.Lg * (L_lau(C.Lw, lam, Kh) + sin6().scale(betah))
ra, rb = R.ab()
W21Bv1 = ynorm_ab(ra, rb, N + 1)
# sanity (not used): finite part of W (B v1) should reproduce v1 up to omega
chk = [ra[k] - v1[k] for k in range(N + 1)] + [rb[k] - v1[N + k] for k in range(1, N + 1)] + [kb[6] - v1[2 * N + 1]]
log('||W21 B v1|| <=', fl_up(W21Bv1), '  sanity ||W11 B v1 - v1|| ~', float(sum(map(abs, chk), arb(0)).mid()))

# ------------------------------------------------------------------ inverse bound
check(omega < 1, 'omega < 1')
b_ = normB / (1 - omega)                 # ||W11^{-1}||
e12 = e12B / (1 - omega)                 # ||W11^{-1} W12||
sigma = eps + n21 * e12                  # ||S - I||
check(sigma < 1, 'sigma < 1')
kappa = (b_ * (1 + (1 + e12) * n21 / (1 - sigma))).max((1 + e12) / (1 - sigma))
gamma = 3 * gY
t1 = Bv1 / (1 - omega)                               # ||W11^{-1} v1||
t21 = W21Bv1 + n21 * omega / (1 - omega) * Bv1       # ||W21 W11^{-1} v1||
xi2 = (v2norm + t21) / (1 - sigma)                   # ||x2||
theta = t1 + (1 + e12) * xi2                         # ||W^{-1} A G(z*)||
K = up(kappa * gamma)
theta = up(theta)
log('b <=', fl_up(b_), ' e12 <=', fl_up(e12), ' sigma <=', fl_up(sigma), ' kappa <=', fl_up(kappa),
    ' gamma <=', fl_up(gamma), ' theta <=', fl_up(theta))

# ------------------------------------------------------------------ Newton-Kantorovich
one = 1 - K * delta_up
check(one > 0, 'one > 0')
disc = one * one - 2 * K * theta
check(disc > 0, 'disc > 0')
tiny = arb(2) ** -100
rm = up(2 * theta / (one + disc.sqrt()) * (1 + tiny))     # slightly above the smaller root
rp = lo((one + disc.sqrt()) / K * (1 - tiny))             # slightly below the larger root
# the three inequalities that Proposition NK of the report needs, checked directly
# (so that the formulas for the roots above need not be trusted):
check(theta + K * (delta_up * rm + rm * rm / 2) <= rm, 'theta + K * (delta_up * rm + rm * rm / 2) <= rm')     # T maps the ball of radius rm into itself
check(K * (delta_up + rm) < 1, 'K * (delta_up + rm) < 1')                             # T contracts on it
check(K * (delta_up + (rm + rp) / 2) <= 1, 'K * (delta_up + (rm + rp) / 2) <= 1')                 # uniqueness in the open ball of radius rp
check(rm < rp, 'rm < rp')
h = K * theta
log('K = kappa*gamma <=', fl_up(K), ' h = K*theta <=', fl_up(h), ' K*delta <=', fl_up(K * delta_up))
log('r_- <=', fl_up(rm), '  r_+ >=', fl_lo(rp))
Rtot = up(delta_up + rm)            # ||w_1 - wbar_1||_X <= Rtot
Rlow = lo(delta_lo - rm)
Runiq = lo(rp - delta_up)           # uniqueness radius about wbar_1
log('||w_1 - wbar_1||_X >=', fl_lo(Rlow), ' and <=', fl_up(Rtot), '  uniqueness radius about wbar_1 >=', fl_lo(Runiq))
check(rm < Runiq, 'rm < Runiq')

# ------------------------------------------------------------------ regularity of w_1
G = 1 << 15
cw = C.Lw.coefs()
vq = [acb(0)] * G; vp = [acb(0)] * G
for k in range(-M, M + 1):
    c = cw[k + M]
    vq[k % G] = -2 * c
    vp[k % G] = abs(k) * c
vq[0] = vq[0] + arb(lam)
vp[0] = vp[0] + 1
valq = acb.dft(vq); valp = acb.dft(vp)           # values on the grid 2 pi l / G (in reversed order)
minq = None; minp = None; maxim = arb(0)
for x, y in zip(valq, valp):
    check(x.imag.contains(0) and y.imag.contains(0), 'x.imag.contains(0) and y.imag.contains(0)')
    minq = x.real if minq is None else minq.min(x.real)
    minp = y.real if minp is None else minp.min(y.real)
lipq = 2 * sum((k * (abs(aw[k]) + abs(bw[k])) for k in range(1, M + 1)), arb(0))       # ||(lam-2w)'||_Y
lipp = sum((k * k * (abs(aw[k]) + abs(bw[k])) for k in range(1, M + 1)), arb(0))       # ||(|D|w)'||_Y
hgrid = arb.pi() / G
q_lower_bar = lo(minq) - hgrid * lipq
p_lower_bar = lo(minp) - hgrid * lipp
q_lower = lo(q_lower_bar - 2 * Rtot)
p_lower = lo(p_lower_bar - Rtot)
check(q_lower > 0 and p_lower > 0, 'q_lower > 0 and p_lower > 0')
log('lam - 2 wbar >=', fl_lo(q_lower_bar), ' 1+|D|wbar >=', fl_lo(p_lower_bar),
    ' (grid minima >=', fl_lo(minq), fl_lo(minp), '; Lipschitz terms <=', fl_up(hgrid * lipq), fl_up(hgrid * lipp), ')')
log('lam - 2 w_1 >=', fl_lo(q_lower), '  1 + |D| w_1 >=', fl_lo(p_lower))
# cross-check of the DFT by direct evaluation at a few grid points
for l in (0, 1, 777, 12345, G - 1):
    z = acb(fmpq(2 * l, G)).exp_pi_i()            # e^{+i u_l}
    val = arb(lam) - 2 * (C.Lw.p(z) / z ** M)
    check(val.real.overlaps(valq[(-l) % G].real), l)

# ------------------------------------------------------------------ beta = 0, minimal period
a6 = abs(aw[6]) - Rtot / 6
check(a6 > 0, 'a6 > 0')
a1 = abs(aw[1]) - Rtot
check(a1 > 0, 'a1 > 0')
log('|a_6(w_1)| >=', fl_lo(a6), ' |a_1(w_1)| >=', fl_lo(a1))

# ------------------------------------------------------------------ no centre of symmetry
wit = []
for m in range(12):
    best = None
    for k in range(1, 61):
        s, c = arb.sin_cos_pi_fmpq(fmpq(k * m, 6))
        im = (aw[k] * s - bw[k] * c) / 2            # Im( hat wbar_k e^{i k m pi/6} )
        margin = abs(im) - Rtot / (2 * k)           # lower bound for |Im( hat w_k e^{i k u0} )|
        if best is None or margin.lower() > best[1].lower():
            best = (k, margin, im)
    check(best[1] > 0, 'best[1] > 0')
    wit.append({'m': m, 'k': best[0], 'Im_bar': float(best[2].mid()), 'lower': fl_lo(best[1])})
    log('u0 = %2d*pi/6: k = %2d, Im(hat wbar_k e^{iku0}) = %+.6e, |Im(hat w_k e^{iku0})| >= %.6e' % (m, best[0], float(best[2].mid()), fl_lo(best[1])))
minwit = min(w['lower'] for w in wit)

check(record() == rec0 and sha256_file(linfile) == lin_sha
      and (dfile is None or sha256_file(dfile) == dfile_sha), 'the programs or the input changed during the run')
# every check above raises when it fails, so reaching this line is the proof of the statements below
out = {'proved': True, 'N': N, 'Mg': Mg, 'M': M, 'centre_degree': Ms, 'dfile': dfile, 'prec': PREC,
       **rec0, 'bhash': lin['bhash'], 'g_sha256': lin['g_sha256'], 'linear_sha256': lin_sha,
       'dfile_sha256': dfile_sha, 'python_optimize': sys.flags.optimize,
       'eps': fl_up(eps), 'omega': fl_up(omega), 'normB': fl_up(normB), 'n21': fl_up(n21), 'e12B': fl_up(e12B),
       'b': fl_up(b_), 'e12': fl_up(e12), 'sigma': fl_up(sigma), 'kappa': fl_up(kappa), 'gamma': fl_up(gamma),
       'normF_Y': fl_up(normF), 'v1': fl_up(v1norm), 'v2': fl_up(v2norm), 'Bv1': fl_up(Bv1), 'W21Bv1': fl_up(W21Bv1),
       'theta': fl_up(theta), 'K': fl_up(K), 'h': fl_up(h), 'delta_up': fl_up(delta), 'delta_lo': fl_lo(delta),
       'r_minus': fl_up(rm), 'r_plus': fl_lo(rp), 'dist_upper': fl_up(Rtot), 'dist_lower': fl_lo(Rlow),
       'uniq_radius_about_wbar': fl_lo(Runiq),
       'q_lower_wbar': fl_lo(q_lower_bar), 'p_lower_wbar': fl_lo(p_lower_bar), 'q_lower_w1': fl_lo(q_lower), 'p_lower_w1': fl_lo(p_lower),
       'a6_lower': fl_lo(a6), 'a1_lower': fl_lo(a1), 'witnesses': wit, 'asymmetry_margin': minwit,
       'seconds': time.time() - t00}
json.dump(out, open('result_%s.json' % name, 'w'), indent=1)
log('written result_%s.json' % name)
