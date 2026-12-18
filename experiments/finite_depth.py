"""Follow the non-symmetric wave w_1 from deep water to finite depth (floating point).

On water of finite depth the equation of Babenko keeps its form with |D| replaced by K_h, the Fourier multiplier
with the symbol k coth(k h) (and 0 for k = 0), where h is the depth of the conformal strip; the depth of the
fluid is d = h - a_0(w).  Starting from the wave w_1 of the deep-water proof, the script solves
F_h(w, lam) + beta sin(6u) = 0, b_6(w) = 0 for decreasing h, either at the fixed speed parameter lam of w_1 or at
a fixed value of the sine part a = <w, s>/<s, s> along the kernel direction s of the deep-water bifurcation
(then lam is free), and prints the depth, the asymmetry, the smallest singular values (up to 800 modes) and the
constant c^2 = q|chi|^2 of Bernoulli's condition with its relative spread on a grid, which checks the equation.

Usage: python experiments/finite_depth.py lam|sine N out.npz h1 h2 ...
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br  # noqa: E402

_kvec = nm.kvec
DEPTH = [np.inf]


def kvec_depth(N):
    k = _kvec(N)
    h = DEPTH[0]
    if np.isinf(h):
        return k
    out = k.copy()
    nz = k > 0
    out[nz] = k[nz] / np.tanh(k[nz] * h)
    return out


nm.kvec = kvec_depth


def asymmetry(x):
    N = nm.nmodes(x)
    c = nm.to_complex(x)[N + 1:]
    k = np.arange(1, N + 1)
    return min(np.sqrt(np.sum(np.abs((c * np.exp(1j * k * m * np.pi / 6)).imag) ** 2)) for m in range(12))


def main(mode, N, out, hs):
    d = np.load("data/proof/p6a_i6.npz")
    x, lam = nm.pad(d["x"].astype(float), N), float(d["lam"])
    e6 = np.zeros(2 * N + 1)
    e6[N + 6] = 1.0
    S = np.arange(2 * N + 1)
    sine = np.zeros(2 * N + 1)
    sine[N + 1:] = x[N + 1:]                 # the odd part of w_1 (b_6 = 0) as the direction of the sine part
    sine /= sine @ sine
    a1 = sine @ x
    rows = []
    for h in [np.inf] + hs:
        DEPTH[0] = h
        if mode == "lam":
            cons = [(e6, 0.0, 0.0), (np.zeros(2 * N + 1), 1.0, lam)]
        else:
            cons = [(e6, 0.0, 0.0), (sine, 0.0, a1)]
        x, lam, beta, res = br.newton(x, lam, S, cons, psi=e6.copy(), maxit=40)
        q = (lam - 2 * nm.to_grid(x, nm.grid_size(N))).min()
        sv = np.linalg.svd(nm.jacobian(x, lam), compute_uv=False)[-3:] if N <= 800 else np.full(3, np.nan)
        M = nm.grid_size(4 * N)
        wg = nm.to_grid(x, M)
        bern = (lam - 2 * wg) * ((1 + nm.to_grid(nm.Dabs(x), M)) ** 2 + nm.to_grid(nm.deriv(x), M) ** 2)
        bspread = (bern.max() - bern.min()) / bern.mean()
        crests = [v for _, v in nm.crest_heights(x, 6)]
        spread = max(crests) - min(crests) if crests else np.nan
        rows.append((h, lam, x[0], h - x[0], asymmetry(x), spread, q, *sv, res, beta, bern.mean(), bspread))
        print(f"h {h:7.3f}  c {np.sqrt(lam):.10f}  a0 {x[0]:+.4e}  d {h - x[0]:8.4f}  asym {asymmetry(x):.3e}  "
              f"spread {spread:.3e}  min(lam-2w) {q:.4f}  sv {sv[0]:.2e} {sv[1]:.2e} {sv[2]:.2e}  res {res:.1e}  "
              f"beta {beta:.1e}  c^2 {bern.mean():.10f} (spread {bspread:.1e})", flush=True)
        np.savez(out, rows=np.array(rows), x=x, lam=lam, h=h)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], [float(v) for v in sys.argv[4:]])
