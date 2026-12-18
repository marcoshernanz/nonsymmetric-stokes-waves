"""Floating-point exploration (no rigor): sizes of the constants for several N.

Usage: python explore.py N Mg [Kextra]
"""
import sys, time
import numpy as np

N = int(sys.argv[1]); Mg = int(sys.argv[2]); Kx = int(sys.argv[3]) if len(sys.argv) > 3 else 600
d = np.load('../input/w1.npz')
a = d['a'].astype(float); b = d['b'].astype(float); lam = float(d['lam'])
M = len(a) - 1
G = 1 << 16  # grid, > 2*(N+Kx+M+Mg)
assert G > 2 * (N + Kx + M + Mg) + 2


def to_grid(a, b):
    """values on the grid of a0 + sum a_k cos + b_k sin"""
    c = np.zeros(G // 2 + 1, dtype=complex)
    n = len(a)
    c[:n] = (a - 1j * b) / 2
    c[0] = a[0]
    return np.fft.irfft(c * G, G) if False else np.fft.irfft(c, G) * G


def from_grid(v, deg):
    c = np.fft.rfft(v) / G
    aa = 2 * c.real[:deg + 1].copy(); bb = -2 * c.imag[:deg + 1].copy()
    aa[0] = c.real[0]; bb[0] = 0
    return aa, bb


k = np.arange(M + 1)
w = to_grid(a, b)
Dw = to_grid(k * a, k * b)
wp = to_grid(k * b, -k * a)
q = lam - 2 * w
print('min q', q.min(), 'max q', q.max(), 'min 1+|D|w', (1 + Dw).min())
ga, gb = from_grid(1 / q, Mg)
print('g coefficient sizes at Mg', abs(ga[-3:]), abs(gb[-3:]), ' ||g||_Y', np.sum(abs(ga)) + np.sum(abs(gb)))
g = to_grid(ga, gb)


def ynorm(v, deg=G // 2 - 1):
    aa, bb = from_grid(v, deg)
    return np.sum(abs(aa)) + np.sum(abs(bb))


e0 = ynorm(g * q - 1); e1 = ynorm(g * (1 + Dw)); e2 = ynorm(g * wp)
print('||gq-1||', e0, '||g(1+Dw)||', e1, "||g w'||", e2)
for NN in (600, 1000, 1500, 2000, 2400, 3000, 3600):
    print('  eps(N=%d) = %.4f' % (NN, e0 + (e1 + e2) / (NN + 1)))
eps = e0 + (e1 + e2) / (N + 1)

# matrix: columns j = cos 0..Nc, sin 1..Nc ; rows up to Nr
Nc = N + Kx; Nr = N + Kx
t0 = time.time()
u = 2 * np.pi * np.arange(G) / G


def col(kind, j):
    """coefficients (a,b) up to degree Nr of g * L h_j, via grid"""
    c = np.zeros(G // 2 + 1, dtype=complex)
    if kind == 0:
        c[j] = 0.5 if j > 0 else 1.0
    else:
        c[j] = -0.5j
    h = np.fft.irfft(c, G) * G
    c2 = c * np.arange(G // 2 + 1)
    Dh = np.fft.irfft(c2, G) * G
    wh = w * h
    cw = np.fft.rfft(wh) * np.arange(G // 2 + 1)
    Dwh = np.fft.irfft(cw, G)
    Lh = lam * Dh - h - h * Dw - w * Dh - Dwh
    return from_grid(g * Lh, Nr)


def resid():
    w2 = w * w
    c = np.fft.rfft(w2) * np.arange(G // 2 + 1)
    F = lam * Dw - w - w * Dw - 0.5 * np.fft.irfft(c, G)
    return F


nrow = 2 * Nr + 2
ncol = 2 * Nc + 2
Wt = np.zeros((nrow, ncol))
wr = np.concatenate([[1.0], np.arange(1, Nr + 1), np.arange(1, Nr + 1), [1.0]])  # row weights... but rows hold Y-coefs (Lambda^{-1} then X weight cancel)
for j in range(Nc + 1):
    aa, bb = col(0, j)
    wj = max(j, 1)
    Wt[0:Nr + 1, j] = aa / wj
    Wt[Nr + 1:2 * Nr + 1, j] = bb[1:] / wj
    if j >= 1:
        aa, bb = col(1, j)
        Wt[0:Nr + 1, Nc + j] = aa / wj
        Wt[Nr + 1:2 * Nr + 1, Nc + j] = bb[1:] / wj
# beta column
s6 = np.sin(6 * u)
aa, bb = from_grid(g * s6, Nr)
Wt[0:Nr + 1, 2 * Nc + 1] = aa
Wt[Nr + 1:2 * Nr + 1, 2 * Nc + 1] = bb[1:]
# last row: b_6 of k
Wt[2 * Nr + 1, Nc + 6] = 1.0 / 6
print('matrix built', time.time() - t0)

# index sets
rows_fin = np.concatenate([np.arange(0, N + 1), Nr + 1 + np.arange(0, N), [2 * Nr + 1]])
rows_tail = np.concatenate([np.arange(N + 1, Nr + 1), Nr + 1 + np.arange(N, Nr)])
cols_fin = np.concatenate([np.arange(0, N + 1), Nc + 1 + np.arange(0, N), [2 * Nc + 1]])
cols_tail = np.concatenate([np.arange(N + 1, Nc + 1), Nc + 1 + np.arange(N, Nc)])
W11 = Wt[np.ix_(rows_fin, cols_fin)]
W12 = Wt[np.ix_(rows_fin, cols_tail)]
W21 = Wt[np.ix_(rows_tail, cols_fin)]
W22 = Wt[np.ix_(rows_tail, cols_tail)]
n1 = lambda A: np.abs(A).sum(axis=0).max()
t0 = time.time()
B = np.linalg.inv(W11)
print('inverse', time.time() - t0)
print('cond-ish: ||W11||', n1(W11), '||B||', n1(B))
om = n1(np.eye(len(B)) - B @ W11)
print('omega', om, 'omega_prime', n1(np.eye(len(B)) - W11 @ B))
BW12 = B @ W12
W21B = W21 @ B
print('||W12||', n1(W12), '||W21||', n1(W21), '||B W12||', n1(BW12), '||W21 B||', n1(W21B))
cs = np.abs(BW12).sum(axis=0)
Kt = Nc - N
print('col sums of BW12 (cos cols) at offsets 1,2,5,10,50,100,200,..:', [float('%.3g' % cs[i]) for i in (0, 1, 4, 9, 49, 99, 199, Kt - 1)])
cs = np.abs(W12).sum(axis=0)
print('col sums of W12 (cos cols):', [float('%.3g' % cs[i]) for i in (0, 1, 4, 9, 49, 99, 199, Kt - 1)])
rs = np.abs(W21).sum(axis=0)
print('col sums of W21: max over cols j<=N-200 :', rs[:N - 200].max(), ' all', rs.max())
print('||W22 - I|| (truncated)', n1(W22 - np.eye(W22.shape[0])), ' eps', eps)
tot = np.abs(W12).sum(axis=0) + np.abs(W22 - np.eye(W22.shape[0])).sum(axis=0)
print('max tail col of ||(W-I)h|| (trunc rows)', tot.max())
# residual
F = resid()
aa, bb = from_grid(g * F, Nr)
v = np.zeros(nrow)
v[0:Nr + 1] = aa; v[Nr + 1:2 * Nr + 1] = bb[1:]
v1 = v[rows_fin]; v2 = v[rows_tail]
print('||v1||', abs(v1).sum(), '||v2|| (rows<=Nr)', abs(v2).sum(), '||B v1||', abs(B @ v1).sum(), '||W21 B v1||', abs(W21B @ v1).sum())
Fa, Fb = from_grid(F, G // 2 - 1)
print('||F||_Y', abs(Fa).sum() + abs(Fb).sum(), ' tail part of F beyond 3000:', abs(Fa[3001:]).sum() + abs(Fb[3001:]).sum())
e21 = n1(W21B); e12 = n1(BW12); bB = n1(B)
eh = max(1, e21) * eps
kap = max(bB + (1 + e12) * e21 / (1 - eh), (1 + e12) / (1 - eh))
gam = 4 * (np.sum(abs(ga)) + np.sum(abs(gb)))
xi2 = (abs(v2).sum() + abs(W21B @ v1).sum()) / (1 - eh)
th = abs(B @ v1).sum() + (1 + e12) * xi2
print('eps_hat', eh, 'kappa', kap, 'gamma', gam, 'theta', th, 'h', kap * gam * th, 'r-', th, 'r+', 2 / (kap * gam))
np.save('B_float_N%d.npy' % N, B) if len(sys.argv) > 4 else None
