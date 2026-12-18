"""Newton's method and continuation for Babenko's equation on invariant subspaces (floating point).

A subspace is given by an index set S of the real layout (see numerics.py) that is invariant under
the nonlinearity, e.g. the cosine modes (functions even about u = 0) or the cosine modes with k in
a set of residues.  Unknowns: x restricted to S, lam, and optionally an unfolding parameter beta
that multiplies a fixed vector psi.  Extra equations are linear: rows (c, d, t) meaning
c . x + d lam = t.
"""
import numpy as np

from . import numerics as nm


def newton(x, lam, S, cons, psi=None, beta=0.0, tol=1e-13, maxit=30, verbose=False):
    """Solve F(x, lam)[S] + beta psi[S] = 0 together with the linear constraints cons.

    cons: list of (c, d, t) with c a full-length vector; the number of unknowns is
    len(S) + 1 (+1 if psi is given), and len(S) + len(cons) equations."""
    x = x.copy()
    n = len(S)
    nun = n + 1 + (psi is not None)
    assert n + len(cons) == nun, (n, len(cons), nun)
    for it in range(maxit):
        Fx = nm.F(x, lam)
        r = Fx[S] + (beta * psi[S] if psi is not None else 0.0)
        rc = np.array([c @ x + d * lam - t for (c, d, t) in cons])
        res = np.concatenate([r, rc])
        J = nm.jacobian(x, lam)[np.ix_(S, S)]
        A = np.zeros((nun, nun))
        A[:n, :n] = J
        A[:n, n] = nm.Dabs(x)[S]
        if psi is not None:
            A[:n, n + 1] = psi[S]
        for i, (c, d, t) in enumerate(cons):
            A[n + i, :n] = c[S]
            A[n + i, n] = d
        dz = np.linalg.solve(A, -res)
        x[S] += dz[:n]
        lam += dz[n]
        if psi is not None:
            beta += dz[n + 1]
        if verbose:
            print(f"  it {it}: |res| = {np.abs(res).max():.3e}, |dz| = {np.abs(dz).max():.3e}")
        if np.abs(dz).max() < tol:
            break
    return x, lam, beta, np.abs(res).max()


def height_functional(N, u1, u2):
    """Row c with c . x = w(u1) - w(u2)."""
    k = np.arange(1, N + 1)
    c = np.zeros(2 * N + 1)
    c[1:N + 1] = np.cos(k * u1) - np.cos(k * u2)
    c[N + 1:] = np.sin(k * u1) - np.sin(k * u2)
    return c


def stokes_even(H, N, x0=None, lam0=None, verbose=False):
    """Class-1 Stokes wave of height H (crest at 0, trough at pi), N cosine modes."""
    if x0 is None:
        x0 = np.zeros(2 * N + 1)
        x0[1] = H / 2
        lam0 = 1.0
    x0 = nm.pad(x0, N)
    S = nm.even_idx(N)
    c = height_functional(N, 0.0, np.pi)
    return newton(x0, lam0, S, [(c, 0.0, H)], verbose=verbose)


def restricted_eigs(x, lam, idx):
    """Eigenvalues of the linearization restricted to the invariant index set idx (sorted)."""
    J = nm.jacobian(x, lam)[np.ix_(idx, idx)]
    ev = np.linalg.eigvals(J)
    return np.sort(ev.real)


class Continuation:
    """Pseudo-arclength continuation of F(x, lam)[S] + beta psi[S] = 0 with linear constraints.

    Unknown vector z = (x[S], lam[, beta]).  The fixed constraints cons (rows (c, d, t)) remove
    the symmetries; the curve is one-dimensional when len(S) + len(cons) + 1 == len(z).
    """

    def __init__(self, x, lam, S, cons, psi=None, beta=0.0, scale=None):
        self.N = nm.nmodes(x)
        self.x = x.copy()
        self.S = np.asarray(S)
        self.cons = cons
        self.psi = psi
        n = len(self.S)
        self.nz = n + 1 + (psi is not None)
        assert n + len(cons) + 1 == self.nz
        self.z = self.pack(x, lam, beta)
        self.scale = np.ones(self.nz) if scale is None else scale

    def pack(self, x, lam, beta):
        z = np.concatenate([x[self.S], [lam]])
        if self.psi is not None:
            z = np.concatenate([z, [beta]])
        return z

    def unpack(self, z):
        x = self.x.copy()
        x[:] = 0
        x[self.S] = z[:len(self.S)]
        lam = z[len(self.S)]
        beta = z[len(self.S) + 1] if self.psi is not None else 0.0
        return x, lam, beta

    def G(self, z):
        x, lam, beta = self.unpack(z)
        r = nm.F(x, lam)[self.S]
        if self.psi is not None:
            r = r + beta * self.psi[self.S]
        rc = np.array([c @ x + d * lam - t for (c, d, t) in self.cons])
        return np.concatenate([r, rc])

    def DG(self, z):
        x, lam, beta = self.unpack(z)
        n = len(self.S)
        A = np.zeros((n + len(self.cons), self.nz))
        A[:n, :n] = nm.jacobian(x, lam)[np.ix_(self.S, self.S)]
        A[:n, n] = nm.Dabs(x)[self.S]
        if self.psi is not None:
            A[:n, n + 1] = self.psi[self.S]
        for i, (c, d, t) in enumerate(self.cons):
            A[n + i, :n] = c[self.S]
            A[n + i, n] = d
        return A

    def tangent(self, z, prev=None):
        """Unit tangent (in the scaled norm); oriented along prev if given."""
        A = self.DG(z)
        if prev is None:
            _, _, Vt = np.linalg.svd(A)
            t = Vt[-1]
        else:
            B = np.vstack([A, (prev * self.scale ** 2)[None, :]])
            rhs = np.zeros(self.nz)
            rhs[-1] = 1.0
            t = np.linalg.solve(B, rhs)
        t = t / np.linalg.norm(t * self.scale)
        if prev is not None and (t * self.scale ** 2) @ prev < 0:
            t = -t
        return t

    def corrector(self, z, z0, t0, ds, tol=1e-13, maxit=8):
        """Newton on G = 0 and <z - z0, t0> = ds.  Returns (z, converged, residual, iterations)."""
        last = np.inf
        for it in range(maxit):
            g = np.concatenate([self.G(z), [((z - z0) * self.scale ** 2) @ t0 - ds]])
            A = np.vstack([self.DG(z), (t0 * self.scale ** 2)[None, :]])
            dz = np.linalg.solve(A, -g)
            z = z + dz
            nd = np.abs(dz).max()
            if nd < tol:
                return z, True, np.abs(g).max(), it + 1
            if nd > 0.5 * last and it >= 2:
                break
            last = nd
        return z, False, np.abs(g).max(), maxit

    def step(self, ds, t=None):
        if t is None:
            t = self.tangent(self.z)
        z, ok, res, its = self.corrector(self.z + ds * t, self.z, t, ds)
        return z, t, ok, res, its
