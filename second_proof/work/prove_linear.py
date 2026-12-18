"""Rigorous constants of the linear part (Arb ball arithmetic).

Usage:  python prove_linear.py N Mg [chunk]

Computes and stores in linear_N{N}_Mg{Mg}.json rigorous upper bounds for
    eps    : ||(W-I)x|| <= eps ||x||  for x in the tail space  (formula of the report)
    omega  : || I - B W11 ||
    normB  : || B ||
    n21    : || W21 ||
    e12B   : || B W12 ||
where W = A DG(zbar), all in the scaled coordinates in which the norm of the
finite part is the plain l^1 norm.  B is a double-precision matrix (stored in
B_N{N}_Mg{Mg}.npy); nothing is assumed about it.  The run can be interrupted
and restarted (checkpoints in ckpt_N{N}_Mg{Mg}.jsonl).
"""
import sys, os, json, time
import numpy as np
from flint import arb, acb, acb_poly, arb_mat, ctx
from common import *

N = int(sys.argv[1]); Mg = int(sys.argv[2])
CH = int(sys.argv[3]) if len(sys.argv) > 3 else 100
PREC = 128
ctx.prec = PREC
ctx.threads = 2
tag = 'N%d_Mg%d' % (N, Mg)
t00 = time.time()
rec0 = record()                  # checksums of the programs and the input when the run starts


def log(*s):
    print('[%7.1fs]' % (time.time() - t00), *s, flush=True)


a, b, lam = load_w1()
M = len(a) - 1
gfile = 'g_Mg%d.npz' % Mg
if os.path.exists(gfile):
    gd = np.load(gfile); ga = [float(x) for x in gd['ga']]; gb = [float(x) for x in gd['gb']]
else:
    ga, gb = make_g(a, b, lam, Mg)
    np.savez(gfile, ga=np.array(ga), gb=np.array(gb))
check(len(ga) == Mg + 1 and gb[0] == 0.0, 'len(ga) == Mg + 1 and gb[0] == 0.0')
C = Cols(a, b, lam, ga, gb)
D = C.D
n = 2 * N + 2
check(N >= 6, 'N >= 6')
log('N =', N, 'Mg =', Mg, 'M =', M, 'n =', n, 'prec =', PREC)

# ---------------------------------------------------------------- tail bound
aw = [arb(x) for x in a]; bw = [arb(x) for x in b]
e0 = ynorm(C.GQ - const(1))                      # ||g q - 1||_Y
e1 = ynorm(C.Lg * (const(1) + C.Lw.absD()))      # ||g (1+|D|w)||_Y
e2 = ynorm(C.Lg * C.Lw.deriv())                  # ||g w'||_Y
gY = ynorm(C.Lg)                                 # ||g||_Y
rho = arb(0)
for nn in range(N + 2, M + 1):
    rho += (nn - (N + 1)) * (abs(aw[nn]) + abs(bw[nn]))
eps = e0 + (e1 + e2 + gY * rho) / (N + 1)
log('||gq-1||_Y <=', fl_up(e0), ' ||g(1+|D|w)||_Y <=', fl_up(e1), " ||g w'||_Y <=", fl_up(e2),
    ' ||g||_Y <=', fl_up(gY), ' rho_{N+1} <=', fl_up(rho))
log('eps <=', fl_up(eps))
check(e0 < 1, 'A not proved injective')

# beta column: g sin(6u)
GS = C.Lg * sin6()
sa6, sb6 = GS.ab()          # degree Mg + 6
def getc(lst, k):
    return lst[k] if k < len(lst) else arb(0)


def fin_col_cos_sin(j, kmax):
    """columns (cos j, sin j) rows a_0..a_kmax, b_1..b_kmax (divided by max(j,1))"""
    return C.real_columns(j, 0, kmax)


# ---------------------------------------------------------------- pass 1: B
bfile = 'B_%s.npy' % tag
if os.path.exists(bfile):
    B = np.load(bfile)
    log('loaded', bfile)
else:
    Wf = np.zeros((n, n))
    for j in range(N + 1):
        ca, cb, sa, sb = C.real_columns(j, 0, N)
        Wf[0:N + 1, j] = [float(x) for x in ca]
        Wf[N + 1:2 * N + 1, j] = [float(x) for x in cb[1:]]
        if j >= 1:
            Wf[0:N + 1, N + j] = [float(x) for x in sa]
            Wf[N + 1:2 * N + 1, N + j] = [float(x) for x in sb[1:]]
        if j % 500 == 0:
            log('pass 1, j =', j)
    Wf[2 * N + 1, N + 6] = 1.0 / 6
    Wf[0:N + 1, 2 * N + 1] = [float(getc(sa6, k)) for k in range(N + 1)]
    Wf[N + 1:2 * N + 1, 2 * N + 1] = [float(getc(sb6, k)) for k in range(1, N + 1)]
    B = np.linalg.inv(Wf)
    check(np.all(np.isfinite(B)), 'np.all(np.isfinite(B))')
    np.save(bfile, B)
    del Wf
    log('B computed and saved')
check(B.shape == (n, n) and B.dtype == np.float64, 'B.shape == (n, n) and B.dtype == np.float64')
bhash = sha256_array(B)

# ---------------------------------------------------------------- B as arb_mat, ||B||
Bm = arb_mat(n, n)
colsum = [arb(0)] * n
for i in range(n):
    row = B[i].tolist()
    for jj in range(n):
        x = row[jj]
        Bm[i, jj] = x
    if i % 1000 == 0:
        log('B -> arb_mat, row', i)
normB = arb(0)
for jj in range(n):
    s = sum(map(abs, map(arb, B[:, jj].tolist())), arb(0))
    normB = normB.max(s)
normB = up(normB)
log('||B|| <=', fl_up(normB))
# spot check that the arb_mat holds exactly the doubles
import random
random.seed(1)
for _ in range(2000):
    i = random.randrange(n); jj = random.randrange(n)
    x = Bm[i, jj]
    check(x.rad() == 0 and float(x) == B[i, jj], 'x.rad() == 0 and float(x) == B[i, jj]')

# ---------------------------------------------------------------- checkpoints
ck = 'ckpt_%s.jsonl' % tag
done = {}
if os.path.exists(ck):
    for l in open(ck):
        r = json.loads(l)
        if r['bhash'] == bhash and r['prec'] == PREC and r.get('code_sha256') == rec0['code_sha256'] \
                and r.get('g_sha256') == sha256_file(gfile):
            done[(r['stage'], r['j0'], r['j1'])] = r


def save_ck(r):
    r['bhash'] = bhash; r['prec'] = PREC; r['code_sha256'] = rec0['code_sha256']; r['g_sha256'] = sha256_file(gfile)
    with open(ck, 'a') as f:
        f.write(json.dumps(r) + '\n')


def colsums(P, ncols, ident):
    """upper bounds of the l^1 norms of the columns of P - (identity part)"""
    ent = P.entries()
    out = []
    for c in range(ncols):
        col = ent[c::ncols]
        if ident is not None and ident[c] is not None:
            col[ident[c]] = col[ident[c]] - 1
        out.append(sum(map(abs, col), arb(0)))
    return out


# ---------------------------------------------------------------- pass 2: W11 (omega, n21)
omega = arb(0); n21 = arb(0)
for j0 in range(0, N + 1, CH):
    j1 = min(j0 + CH, N + 1)
    key = ('W11', j0, j1)
    if key in done:
        omega = omega.max(unex(done[key]['omega'])); n21 = n21.max(unex(done[key]['n21']))
        continue
    last = (j1 == N + 1)
    ncols = 2 * (j1 - j0) - (1 if j0 == 0 else 0) + (1 if last else 0)
    S = arb_mat(n, ncols)
    ident = []
    c = 0
    n21c = arb(0)
    for j in range(j0, j1):
        kmax = j + D
        ca, cb, sa, sb = C.real_columns(j, 0, kmax)
        kinds = ((ca, cb, j),) if j == 0 else ((ca, cb, j), (sa, sb, N + j))
        for xa, xb, idx in kinds:
            for k in range(N + 1):
                S[k, c] = xa[k]
            for k in range(1, N + 1):
                S[N + k, c] = xb[k]
            if idx == N + 6:
                S[2 * N + 1, c] = arb(1) / 6          # b_6(sin 6u)/||sin 6u||_X
            tail = sum(map(abs, xa[N + 1:]), arb(0)) + sum(map(abs, xb[N + 1:]), arb(0))
            n21c = n21c.max(tail)
            ident.append(idx); c += 1
    if last:
        for k in range(N + 1):
            S[k, c] = getc(sa6, k)
        for k in range(1, N + 1):
            S[N + k, c] = getc(sb6, k)
        tail = sum(map(abs, sa6[N + 1:]), arb(0)) + sum(map(abs, sb6[N + 1:]), arb(0))
        n21c = n21c.max(tail)
        ident.append(2 * N + 1); c += 1
    check(c == ncols, 'c == ncols')
    P = Bm * S
    cs = colsums(P, ncols, ident)
    om = arb(0)
    for s in cs:
        om = om.max(s)
    om = up(om); n21c = up(n21c)
    check(om.is_finite() and n21c.is_finite(), 'om.is_finite() and n21c.is_finite()')
    save_ck({'stage': 'W11', 'j0': j0, 'j1': j1, 'omega': ex(om), 'n21': ex(n21c)})
    omega = omega.max(om); n21 = n21.max(n21c)
    log('W11 columns j in [%d,%d): omega_chunk <= %.3e, n21_chunk <= %.4f' % (j0, j1, fl_up(om), fl_up(n21c)))
    del S, P, cs
omega = up(omega); n21 = up(n21)
log('omega = ||I - B W11|| <=', fl_up(omega), '  n21 = ||W21|| <=', fl_up(n21))

# ---------------------------------------------------------------- W12: columns N < j <= N + D
e12B = arb(0)
for j0 in range(N + 1, N + D + 1, CH):
    j1 = min(j0 + CH, N + D + 1)
    key = ('W12', j0, j1)
    if key in done:
        e12B = e12B.max(unex(done[key]['e12B']))
        continue
    ncols = 2 * (j1 - j0)
    S = arb_mat(n, ncols)
    c = 0
    for j in range(j0, j1):
        ca, cb, sa, sb = C.real_columns(j, 0, N)
        for xa, xb in ((ca, cb), (sa, sb)):
            for k in range(N + 1):
                S[k, c] = xa[k]
            for k in range(1, N + 1):
                S[N + k, c] = xb[k]
            c += 1
    P = Bm * S
    cs = colsums(P, ncols, None)
    e = arb(0)
    for s in cs:
        e = e.max(s)
    e = up(e)
    check(e.is_finite(), 'e.is_finite()')
    save_ck({'stage': 'W12', 'j0': j0, 'j1': j1, 'e12B': ex(e)})
    e12B = e12B.max(e)
    if ((j0 - N - 1) // CH) % 5 == 0:
        log('W12 columns j in [%d,%d): ||B W12 chunk|| <= %.4e' % (j0, j1, fl_up(e)))
    del S, P, cs
e12B = up(e12B)
log('e12B = ||B W12|| <=', fl_up(e12B))

check(record() == rec0, 'the programs or the input changed during the run')
# every check above raises when it fails, so reaching this line is the proof of the bounds below
res = {'proved': True, 'N': N, 'Mg': Mg, 'M': M, 'prec': PREC, 'bhash': bhash, 'g_file': gfile,
       'g_sha256': sha256_file(gfile), **rec0, 'python_optimize': sys.flags.optimize,
       'eps': ex(up(eps)), 'e0': ex(up(e0)), 'e1': ex(up(e1)), 'e2': ex(up(e2)), 'gY': ex(up(gY)),
       'rho': ex(up(rho)), 'omega': ex(omega), 'normB': ex(normB), 'n21': ex(n21), 'e12B': ex(e12B),
       'approx': {'eps': fl_up(eps), 'e0': fl_up(e0), 'e1': fl_up(e1), 'e2': fl_up(e2), 'gY': fl_up(gY),
                  'rho': fl_up(rho), 'omega': fl_up(omega), 'normB': fl_up(normB), 'n21': fl_up(n21),
                  'e12B': fl_up(e12B)},
       'seconds': time.time() - t00}
json.dump(res, open('linear_%s.json' % tag, 'w'), indent=1)
log('written linear_%s.json' % tag)
