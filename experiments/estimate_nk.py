"""Floating-point estimate of the quantities of the Newton-Kantorovich argument (no rigor).

System: z = (w, beta),  G(z) = (F(w, lam) + beta sin(6u), b_6(w)),  lam fixed.
Preconditioner A0 = diag(Lambda^{-1} M_g, 1) with g ~ 1/(lam - 2 wbar); T = A0 DG(zbar).
Norms: ||w||_X = |a_0| + sum_k k (|a_k| + |b_k|), and theta = 1 for beta.

Block bounds with the finite part F = (modes <= N, beta) and the tail:
  b    = ||T11^{-1}||,  e21p = ||T21 T11^{-1}||,  e12 = ||T11^{-1} T12||,
  eps  >= ||(T - I) h|| / ||h|| for h in the tail,
  sigma = max(1, e21p) eps,  s = 1/(1 - sigma),
  kappa = max(b + (1 + e12) e21p s, (1 + e12) s)  >= ||T^{-1}||,
  eta  >= ||T^{-1} A0 G(zbar)||,  gamma = 4 max(||g||, 1),  h = kappa gamma eta <= 1/2 needed.
Usage: python experiments/estimate_nk.py samples.npz key M Mg N
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br  # noqa: E402


def colnorms(A, wrow, wcol):
    return (np.abs(A) * wrow[:, None]).sum(0) / wcol


def main(path, key, M, Mg, N):
    d = np.load(path)
    x0, lam = d["x" + key], float(d["lam" + key])
    t0 = time.time()
    # Galerkin solution with M modes at fixed lam (b_6 = 0, unfolding sin 6u)
    x = nm.pad(x0, M)
    e6 = np.zeros(2 * M + 1)
    e6[M + 6] = 1
    psi = np.zeros(2 * M + 1)
    psi[M + 6] = 1
    lc = np.zeros(2 * M + 1)
    x, lam2, beta, res = br.newton(x, lam, np.arange(2 * M + 1), [(e6, 0.0, 0.0), (lc, 1.0, lam)], psi=psi)
    x[M + 6] = 0.0
    print(f"Galerkin M={M}: res={res:.1e} beta={beta:.1e} [{time.time() - t0:.0f}s]", flush=True)
    m = M + Mg
    K = N + m                       # modes of the big matrices
    # g = 1/(lam - 2 w) truncated to Mg modes
    Mgr = nm.grid_size(max(M, Mg) * 4)
    wg = nm.to_grid(x, Mgr)
    g = nm.from_grid(1.0 / (lam - 2 * wg), Mg)
    c = -2 * x
    c[0] += lam
    gc = nm.mul(nm.pad(g, M + Mg), nm.pad(c, M + Mg))
    gc[0] -= 1
    kM = nm.kvec(M + Mg)
    nrm = lambda f: np.abs(f).sum()
    eps_g = nrm(gc)
    one_Dw = nm.Dabs(x)
    one_Dw[0] += 1
    P2 = nm.mul(nm.pad(g, M + Mg), nm.pad(one_Dw, M + Mg))
    P3 = nm.mul(nm.pad(g, M + Mg), nm.pad(nm.deriv(x), M + Mg))
    ng = nrm(g)
    eps = eps_g + (nrm(P2) + nrm(P3)) / (N + 1) if N >= M else eps_g + (nrm(P2) + ng * nrm(nm.Dabs(x))) / (N + 1)
    print(f"|g|={ng:.1f} eps_g={eps_g:.2e} |P2|={nrm(P2):.1f} |P3|={nrm(P3):.1f} eps={eps:.3f}", flush=True)
    # big matrices
    xK = nm.pad(x, K)
    L = nm.jacobian(xK, lam)          # (2K+1)^2, exact for columns whose image stays below K
    G = nm.mult_matrix(g, K, K)
    W = (G @ L) / np.maximum(nm.kvec(K), 1)[:, None]
    del G, L
    # psi column and ell row
    Fi = np.concatenate([np.arange(0, N + 1), np.arange(K + 1, K + N + 1)])          # finite modes
    Ti = np.concatenate([np.arange(N + 1, K + 1), np.arange(K + N + 1, 2 * K + 1)])  # tail modes (<= K)
    gpsi = nm.mul(nm.pad(g, K), nm.pad(psi, K)) / np.maximum(nm.kvec(K), 1)
    n = len(Fi) + 1
    T11 = np.zeros((n, n))
    T11[:-1, :-1] = W[np.ix_(Fi, Fi)]
    T11[:-1, -1] = gpsi[Fi]
    T11[-1, list(Fi).index(K + 6)] = 1.0
    T21 = np.zeros((len(Ti), n))
    T21[:, :-1] = W[np.ix_(Ti, Fi)]
    T21[:, -1] = gpsi[Ti]
    T12 = W[np.ix_(Fi, Ti)]
    T12 = np.vstack([T12, np.zeros((1, len(Ti)))])
    kK = np.maximum(nm.kvec(K), 1)
    wF = np.concatenate([kK[Fi], [1.0]])
    wT = kK[Ti]
    B = np.linalg.inv(T11)
    b = colnorms(B, wF, wF).max()
    e21p = colnorms(T21 @ B, wT, wF).max()
    e12 = colnorms(B @ T12, wF, wT).max()
    sigma = max(1, e21p) * eps
    s = 1 / (1 - sigma)
    kappa = max(b + (1 + e12) * e21p * s, (1 + e12) * s)
    # eta: v = A0 G(zbar)
    Fr = nm.F(nm.pad(x, 2 * M), lam)              # all modes up to 2M
    v = nm.mul(nm.pad(g, 2 * M + Mg), nm.pad(Fr, 2 * M + Mg)) / np.maximum(nm.kvec(2 * M + Mg), 1)
    kv = 2 * M + Mg
    vF = np.concatenate([v[:N + 1], v[kv + 1:kv + N + 1], [0.0]])
    nvT = (np.abs(v[N + 1:kv + 1]) * np.arange(N + 1, kv + 1)).sum() + \
        (np.abs(v[kv + N + 1:]) * np.arange(N + 1, kv + 1)).sum()
    BvF = B @ vF
    nBvF = (np.abs(BvF) * wF).sum()
    nT21BvF = (np.abs(T21 @ BvF) * wT).sum()
    xT = s * (nvT + nT21BvF)
    xF = nBvF + e12 * xT
    eta = xF + xT
    gamma = 4 * max(ng, 1.0)
    h = kappa * gamma * eta
    print(f"N={N} M={M} Mg={Mg}: b={b:.3e} e21p={e21p:.3f} e12={e12:.3f} sigma={sigma:.3f} kappa={kappa:.3e} "
          f"|vF|={nBvF:.2e} |vT|={nvT:.2e} eta={eta:.2e} gamma={gamma:.0f} h={h:.2e} [{time.time() - t0:.0f}s]",
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
