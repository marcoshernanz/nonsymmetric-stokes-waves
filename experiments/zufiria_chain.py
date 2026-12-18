"""Floating-point reproduction of Zufiria's chain of bifurcations (J. Fluid Mech. 181, 1987).

Period 2pi with six crests, trough at u = 0.  Branches:
  P-1   the Stokes wave of period pi/3 (cosine modes k = 0 mod 6),
  P3    period-tripling point on P-1 (kernel in the cosine modes k = 2, 4 mod 6),
  P-3   period pi (cosine modes, k even), followed toward decreasing speed,
  P36   period doubling on P-3 (kernel in the cosine modes with k odd),
  P-6   period 2pi, even about u = 0 (all cosine modes),
  P6b   symmetry breaking on P-6 (second kernel vector in the sine modes),
  P-6a  non-symmetric waves.
Usage: python experiments/zufiria_chain.py N1 out.npz   (N = 6 N1 modes)
"""
import sys
import time

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br  # noqa: E402


def main(N1, out):
    N = 6 * N1
    t0 = time.time()
    res = {"N": N}

    def to6(X1):
        x = np.zeros(2 * N + 1)
        x[0] = X1[0] / 6
        for j in range(1, N1 + 1):
            x[6 * j] = (-1) ** j * X1[j] / 6
        return x

    # --- P-1 and the period-tripling point P3
    st = {"x1": None, "lam1": None}
    for H in np.linspace(0.05, 0.809, 30):
        st["x1"], st["lam1"], _, _ = br.stokes_even(H, N1, st["x1"], st["lam1"])
    C2 = nm.residue_idx(N, [2, 4], 6, "even")

    def eig_p1(H, idx):
        st["x1"], st["lam1"], _, _ = br.stokes_even(H, N1, st["x1"], st["lam1"])
        x, lam = to6(st["x1"]), st["lam1"] / 6
        ev, V = np.linalg.eig(nm.jacobian(x, lam)[np.ix_(idx, idx)])
        i = np.argmin(np.abs(ev))
        return ev[i].real, V[:, i].real, x, lam

    H3 = brentq(lambda H: eig_p1(H, C2)[0], 0.809, 0.810, xtol=1e-14)
    _, v, x3, lam3 = eig_p1(H3, C2)
    phi = np.zeros(2 * N + 1)
    phi[C2] = v
    phi /= np.abs(phi).max()
    res.update(H3=H3, x3=x3, lam3=lam3, phi3=phi)
    print(f"P3: H1 = {H3:.12f}, c = {np.sqrt(lam3):.10f}  [{time.time() - t0:.0f}s]", flush=True)

    # --- P-3 toward decreasing speed and the period-doubling point P36
    Sev = np.array([0] + [k for k in range(1, N + 1) if k % 2 == 0])
    Codd = np.array([k for k in range(1, N + 1) if k % 2 == 1])
    st3 = {"x": x3 + 1.5e-4 * phi, "lam": lam3}
    if np.sqrt(br.newton(st3["x"], lam3, Sev, [(phi, 0.0, phi @ x3 + 1.5e-4)])[1]) > np.sqrt(lam3):
        phi = -phi
        st3["x"] = x3 + 1.5e-4 * phi

    def eig_p3(s):
        x, lam, _, _ = br.newton(st3["x"], st3["lam"], Sev, [(phi, 0.0, phi @ x3 + s)])
        st3["x"], st3["lam"] = x, lam
        ev, V = np.linalg.eig(nm.jacobian(x, lam)[np.ix_(Codd, Codd)])
        i = np.argmin(np.abs(ev))
        return ev[i].real, V[:, i].real, x, lam

    s36 = brentq(lambda s: eig_p3(s)[0], 1.0e-4, 2.5e-4, xtol=1e-15)
    _, v, x36, lam36 = eig_p3(s36)
    psi = np.zeros(2 * N + 1)
    psi[Codd] = v
    psi /= np.abs(psi).max()
    res.update(x36=x36, lam36=lam36, psi36=psi)
    print(f"P36: c = {np.sqrt(lam36):.10f}  [{time.time() - t0:.0f}s]", flush=True)

    # --- P-6 and the symmetry-breaking point P6b
    Sc, So = nm.even_idx(N), nm.odd_idx(N)
    st6 = {"x": x36 + 4e-4 * psi, "lam": lam36}

    def eig_p6(s2):
        x, lam, _, _ = br.newton(st6["x"], st6["lam"], Sc, [(psi, 0.0, psi @ x36 + s2)])
        st6["x"], st6["lam"] = x, lam
        ev, V = np.linalg.eig(nm.jacobian(x, lam)[np.ix_(So, So)])
        o = np.argsort(np.abs(ev))
        return ev[o[1]].real, V[:, o[1]].real, x, lam

    s6b = brentq(lambda s: eig_p6(s)[0], 4e-4, 5e-4, xtol=1e-15)
    _, v, x6b, lam6b = eig_p6(s6b)
    chi = np.zeros(2 * N + 1)
    chi[So] = v
    chi /= np.abs(chi).max()
    res.update(x6b=x6b, lam6b=lam6b, chi6b=chi)
    print(f"P6b: c = {np.sqrt(lam6b):.10f}  [{time.time() - t0:.0f}s]", flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
