"""The bifurcation points P3, P3,6 and P6b as functions of the depth, in floating point.

The zero of the desingularized system of a stage (p3, p36 or p6b) at s = 0 (nsw/segment.py) is continued in mu = exp(-2h)
from deep water (mu = 0) to h = 1 (mu = exp(-2)), with the symbol k coth(kh) in the floating-point functions of
nsw/numerics.py.  At each step the script prints lam, min(lam - 2p), the size of the last Fourier coefficients of p
and r, and at some steps the smallest singular value of the Jacobian.  With --cheb it also fits the zero by
Chebyshev polynomials in mu on the three intervals of the curve in the depth and prints the decay of their
coefficients.
With --hmin=H the continuation goes on below h = 1 in steps of 0.05 down to 0.8 and then in steps of --hstep
(default 0.05) down to H, with the singular values at every step below h = 1 if --svd.
Run: python experiments/bif_depth.py STAGE N [--svd] [--cheb] [--hmin=H] [--hstep=S]"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm  # noqa: E402
from nsw import segment as sg  # noqa: E402
from nsw.cheb import coeffs_from_values, nodes_float  # noqa: E402

deep = nm.kvec
cur = [0.0]                                        # mu


def kvec_mu(n):
    k = deep(n)
    mu = cur[0]
    if mu == 0:
        return k
    out = k.astype(float).copy()
    nz = k > 0
    kk = k[nz].astype(float)
    out[nz] = kk * (1 + mu ** kk) / (1 - mu ** kk)  # k coth(k h) with mu = exp(-2h)
    return out


def main(stage, N, svd=False, cheb=False, hmin=1.0, hstep=0.05):
    nm.kvec = kvec_mu
    ell, rho, z = sg.start(stage, N)
    D, _ = sg.stage_systems(stage, N, ell, rho)

    def solve(mu, z):
        cur[0] = mu
        z, res = D.newton(z, 0.0, rho, maxit=60)
        return z, res

    def report(mu, z, res, do_svd):
        p, r, lam, beta = D.split(z)
        wg = nm.to_grid(p, nm.grid_size(4 * N))
        k = np.abs(deep(N))
        tailp = np.abs(p[N - 50:N + 1]).max()
        tailr = max(np.abs(r[N - 50:N + 1]).max(), np.abs(r[2 * N - 50:]).max())
        h = -0.5 * np.log(mu) if mu > 0 else np.inf
        line = (f"h = {h:7.4f} mu = {mu:.5f}: res {res:.1e} lam {lam:.15f} c {np.sqrt(lam):.12f} "
                f"min(lam-2p) {(lam - 2 * wg).min():.4f} a6(p) {p[6]:+.4e} tail p {tailp:.1e} r {tailr:.1e} "
                f"beta {beta:+.1e}")
        if do_svd:
            s = np.linalg.svd(D.DH(z, 0.0), compute_uv=False)
            line += f" smin {s[-1]:.2e} smin2 {s[-2]:.2e}"
        print(line, flush=True)
        return lam

    hs = [np.inf, 12, 10, 8, 7, 6, 5, 4.5, 4, 3.5, 3, 2.75, 2.5, 2.25, 2, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2,
          1.15, 1.1, 1.05, 1.0]
    hs += [h for h in np.arange(0.95, max(hmin, 0.8) - 1e-9, -0.05)]
    hs += [h for h in np.arange(0.8 - hstep, hmin - 1e-9, -hstep)]
    for i, h in enumerate(hs):
        mu = 0.0 if np.isinf(h) else float(np.exp(-2 * h))
        z, res = solve(mu, z)
        report(mu, z, res, svd and (i % 4 == 0 or h < 1 or h == hs[-1]))

    if cheb:
        # Chebyshev fits in mu on [0, e^-4], [e^-4, e^-3], [e^-3, e^-2] (the intervals of data/dseg)
        cur[0] = 0.0
        ell, rho, z0 = sg.start(stage, N)
        for (m0, m1) in [(0.0, np.exp(-4)), (np.exp(-4), np.exp(-3)), (np.exp(-3), np.exp(-2))]:
            nn = 24
            ts = nodes_float(nn)
            Z = []
            z = z0
            # continue to the left end, then along the nodes in increasing mu
            for mu in np.linspace(0, m0, 6)[1:] if m0 > 0 else []:
                z, _ = solve(mu, z)
            for t in sorted(ts):
                z, res = solve((m0 + m1) / 2 + (m1 - m0) / 2 * t, z)
                Z.append(z)
            order = np.argsort(ts)
            vals = np.zeros((nn, len(z)))
            vals[order] = np.array(Z)
            C = coeffs_from_values(vals)
            nrm = np.abs(C).sum(axis=1)
            print(f"mu in [{m0:.5f}, {m1:.5f}]: Chebyshev coefficient norms "
                  + " ".join(f"{x:.1e}" for x in nrm[:16]), flush=True)
    nm.kvec = deep


if __name__ == "__main__":
    opt = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv if "=" in a}
    main(sys.argv[1], int(sys.argv[2]), "--svd" in sys.argv, "--cheb" in sys.argv, opt.get("--hmin", 1.0),
         opt.get("--hstep", 0.05))
