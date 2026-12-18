"""Floating-point location of Zufiria's chain of bifurcations on water of finite depth.

The steps of zufiria_chain.py with |D| replaced by K_h, the multiplier with the symbol k coth(k h), where h is the
depth of the conformal strip of the wave with six crests in the period 2 pi. The Stokes wave with one crest in the
period 2 pi of the first step is the same wave scaled by 6, on the depth 6h. Instead of the fixed brackets of the
deep-water script, each bifurcation point is located by a scan for a sign change of the eigenvalue that crosses
zero, and refined by brentq. h = inf gives the deep-water chain.
Usage: python experiments/chain_depth.py N1 h out.npz   (N = 6 N1 modes)
"""
import sys
import time

import numpy as np
from scipy.optimize import brentq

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


def crossing(J, skip=0):
    """A continuous function of the matrix that changes sign where a real eigenvalue crosses zero: the sign of
    the product of the eigenvalues times the smallest modulus, with the `skip` eigenvalues of smallest modulus left
    out (the translation w' in the sine class). Returns it with the eigenvector of that smallest eigenvalue."""
    ev, V = np.linalg.eig(J)
    o = np.argsort(np.abs(ev))[skip:]
    sign = np.sign(np.prod(np.sign(ev[o].real[np.abs(ev[o].imag) < 1e-12 * np.abs(ev[o]).max()])))
    return sign * np.abs(ev[o[0]]), V[:, o[0]].real


def scan(f, grid, label):
    """First sign change of f on the grid (followed in order), refined by brentq."""
    prev = None
    for s in grid:
        v = f(s)
        print(f"  {label}: {s:.6e} -> {v:+.4e}", flush=True)
        if prev is not None and np.sign(v) != np.sign(prev[1]):
            return brentq(f, prev[0], s, xtol=1e-15)
        prev = (s, v)
    raise RuntimeError(f"{label}: no sign change on the grid")


def main(N1, h, out):
    N = 6 * N1
    t0 = time.time()
    res = {"N": N, "h": h}

    def to6(X1):
        x = np.zeros(2 * N + 1)
        x[0] = X1[0] / 6
        for j in range(1, N1 + 1):
            x[6 * j] = (-1) ** j * X1[j] / 6
        return x

    # --- P-1 and the period-tripling point P3 (the wave with one crest lives on the depth 6h)
    st = {"x1": None, "lam1": None}
    DEPTH[0] = 6 * h
    for H in np.linspace(0.05, 0.70, 27):
        st["x1"], st["lam1"], _, _ = br.stokes_even(H, N1, st["x1"], st["lam1"])
    C2 = nm.residue_idx(N, [2, 4], 6, "even")

    def eig_p1(H, idx):
        DEPTH[0] = 6 * h
        st["x1"], st["lam1"], _, _ = br.stokes_even(H, N1, st["x1"], st["lam1"])
        DEPTH[0] = h
        x, lam = to6(st["x1"]), st["lam1"] / 6
        val, vec = crossing(nm.jacobian(x, lam)[np.ix_(idx, idx)])
        return val, vec, x, lam

    H3 = scan(lambda H: eig_p1(H, C2)[0], np.linspace(0.70, 0.86, 33), "P-1")
    _, v, x3, lam3 = eig_p1(H3, C2)
    phi = np.zeros(2 * N + 1)
    phi[C2] = v
    phi /= np.abs(phi).max()
    res.update(H3=H3, x3=x3, lam3=lam3, phi3=phi)
    print(f"P3: H1 = {H3:.12f}, c = {np.sqrt(lam3):.10f}  [{time.time() - t0:.0f}s]", flush=True)

    # --- P-3 toward decreasing speed and the period-doubling point P36
    DEPTH[0] = h
    Sev = np.array([0] + [k for k in range(1, N + 1) if k % 2 == 0])
    Codd = np.array([k for k in range(1, N + 1) if k % 2 == 1])
    st3 = {"x": x3 + 1.5e-4 * phi, "lam": lam3}
    if np.sqrt(br.newton(st3["x"], lam3, Sev, [(phi, 0.0, phi @ x3 + 1.5e-4)])[1]) > np.sqrt(lam3):
        phi = -phi
        st3["x"] = x3 + 1.5e-4 * phi

    def eig_p3(s):
        x, lam, _, _ = br.newton(st3["x"], st3["lam"], Sev, [(phi, 0.0, phi @ x3 + s)])
        st3["x"], st3["lam"] = x, lam
        val, vec = crossing(nm.jacobian(x, lam)[np.ix_(Codd, Codd)])
        return val, vec, x, lam

    s36 = scan(lambda s: eig_p3(s)[0], np.linspace(2e-5, 2e-3, 100), "P-3")
    _, v, x36, lam36 = eig_p3(s36)
    psi = np.zeros(2 * N + 1)
    psi[Codd] = v
    psi /= np.abs(psi).max()
    res.update(s36=s36, x36=x36, lam36=lam36, psi36=psi)
    print(f"P36: s = {s36:.6e}, c = {np.sqrt(lam36):.10f}  [{time.time() - t0:.0f}s]", flush=True)

    # --- P-6 and the symmetry-breaking point P6b (the second smallest eigenvalue: the smallest is w')
    Sc, So = nm.even_idx(N), nm.odd_idx(N)
    st6 = {"x": x36 + 4e-5 * psi, "lam": lam36}

    def eig_p6(s2):
        x, lam, _, _ = br.newton(st6["x"], st6["lam"], Sc, [(psi, 0.0, psi @ x36 + s2)])
        st6["x"], st6["lam"] = x, lam
        val, vec = crossing(nm.jacobian(x, lam)[np.ix_(So, So)], skip=1)
        return val, vec, x, lam

    s6b = scan(lambda s: eig_p6(s)[0], np.linspace(4e-5, 4e-3, 100), "P-6")
    _, v, x6b, lam6b = eig_p6(s6b)
    chi = np.zeros(2 * N + 1)
    chi[So] = v
    chi /= np.abs(chi).max()
    res.update(s6b=s6b, x6b=x6b, lam6b=lam6b, chi6b=chi)
    print(f"P6b: s = {s6b:.6e}, c = {np.sqrt(lam6b):.10f}  [{time.time() - t0:.0f}s]", flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
