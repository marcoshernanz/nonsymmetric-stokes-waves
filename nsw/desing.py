"""Desingularized system for a symmetry-breaking pitchfork (floating point).

Write w = e + t o with e even (cosine modes) and o odd (sine modes).  Since F is quadratic and
equivariant under u -> -u,
    F(e + t o) = [F(e) + t^2/2 D^2F[o, o]]  +  t DF(e) o      (even part + odd part).
Unknowns z = (e, o, lam, beta) with e in the cosine modes 0..N, o in the sine modes 1..N; parameter t:
    A = F(e, lam) + t^2/2 D^2F[o, o] = 0        (cosine modes)
    B = DF(e, lam) o + beta sin(6u)  = 0        (sine modes)
    b_6(o) = 0,   ell(o) = rho.
At t = 0 a zero is a symmetric wave e whose linearization on odd functions has the kernel spanned by
e' and o.  Layout of z: [a_0..a_N of e, b_1..b_N of o, lam, beta].
"""
import numpy as np

from . import numerics as nm


def d2F(o, h):
    """D^2F[o, h] = -o|D|h - h|D|o - |D|(o h)."""
    return -nm.mul(o, nm.Dabs(h)) - nm.mul(h, nm.Dabs(o)) - nm.Dabs(nm.mul(o, h))


class Desing:
    def __init__(self, N, ell, rho):
        self.N = N
        self.C = np.arange(0, N + 1)
        self.S = np.arange(N + 1, 2 * N + 1)
        self.ell = ell          # vector on the sine modes 1..N
        self.rho = rho

    def split(self, z):
        N = self.N
        e = np.zeros(2 * N + 1)
        o = np.zeros(2 * N + 1)
        e[self.C] = z[:N + 1]
        o[self.S] = z[N + 1:2 * N + 1]
        return e, o, z[2 * N + 1], z[2 * N + 2]

    def pack(self, e, o, lam, beta):
        return np.concatenate([e[self.C], o[self.S], [lam, beta]])

    def H(self, z, t):
        e, o, lam, beta = self.split(z)
        N = self.N
        A = nm.F(e, lam) + 0.5 * t * t * d2F(o, o)
        B = nm.jacobian(e, lam) @ o
        B[N + 6] += beta
        return np.concatenate([A[self.C], B[self.S], [o[N + 6], self.ell @ o[self.S] - self.rho]])

    def DH(self, z, t):
        e, o, lam, beta = self.split(z)
        N = self.N
        Je = nm.jacobian(e, lam)
        Jo = nm.jacobian(o, 0.0) + np.eye(2 * N + 1)      # h -> D^2F[o, h]
        n = 2 * N + 3
        A = np.zeros((n, n))
        A[:N + 1, :N + 1] = Je[np.ix_(self.C, self.C)]
        A[:N + 1, N + 1:2 * N + 1] = t * t * Jo[np.ix_(self.C, self.S)]
        A[:N + 1, 2 * N + 1] = nm.Dabs(e)[self.C]
        A[N + 1:2 * N + 1, :N + 1] = Jo[np.ix_(self.S, self.C)]
        A[N + 1:2 * N + 1, N + 1:2 * N + 1] = Je[np.ix_(self.S, self.S)]
        A[N + 1:2 * N + 1, 2 * N + 1] = nm.Dabs(o)[self.S]
        A[N + 6, 2 * N + 2] = 1.0                          # beta sin(6u): row of the sine mode 6
        A[2 * N + 1, N + 6] = 1.0                          # b_6(o)
        A[2 * N + 2, N + 1:2 * N + 1] = self.ell
        return A

    def newton(self, z, t, tol=1e-14, maxit=20):
        for _ in range(maxit):
            dz = np.linalg.solve(self.DH(z, t), -self.H(z, t))
            z = z + dz
            if np.abs(dz).max() < tol:
                break
        return z, np.abs(self.H(z, t)).max()


def class_indices(N, cls):
    """Indices in the real layout with N modes of a class (kind, modulus, residues): kind "cos" or
    "sin", and the modes k >= 0 (k >= 1 for sin) with k % modulus in residues."""
    kind, mod, res = cls
    if kind == "cos":
        return np.array([k for k in range(0, N + 1) if k % mod in res], dtype=int)
    return np.array([N + k for k in range(1, N + 1) if k % mod in res], dtype=int)


class DesingClasses:
    """The desingularized system at s = 0 for a bifurcation from a curve in the class P (function p)
    into the class R (function r), both invariant, with P P in P, P R in R and R R in P + R:
        P-part:  F(p, lam) + s^2/2 [D^2F[r, r]]_P = 0,
        R-part:  DF(p, lam) r + s/2 [D^2F[r, r]]_R (+ beta sin 6u if phase) = 0,
        ell(r) = rho  (and b_6(r) = 0 if phase).
    Unknowns z = (p on P, r on R, lam[, beta])."""

    def __init__(self, N, clsP, clsR, ell, rho, phase=False):
        self.N = N
        self.P = class_indices(N, clsP)
        self.R = class_indices(N, clsR)
        self.ell = ell              # vector on the indices R
        self.rho = rho
        self.phase = phase
        self.n = len(self.P) + len(self.R) + 1 + int(phase)

    def split(self, z):
        N = self.N
        p = np.zeros(2 * N + 1)
        r = np.zeros(2 * N + 1)
        nP, nR = len(self.P), len(self.R)
        p[self.P] = z[:nP]
        r[self.R] = z[nP:nP + nR]
        beta = z[nP + nR + 1] if self.phase else 0.0
        return p, r, z[nP + nR], beta

    def pack(self, p, r, lam, beta=0.0):
        z = np.concatenate([p[self.P], r[self.R], [lam]])
        return np.concatenate([z, [beta]]) if self.phase else z

    def H(self, z, s):
        p, r, lam, beta = self.split(z)
        N = self.N
        Q = d2F(r, r)
        A = nm.F(p, lam) + 0.5 * s * s * Q
        B = nm.jacobian(p, lam) @ r + 0.5 * s * Q
        if self.phase:
            B[N + 6] += beta
        out = [A[self.P], B[self.R], [self.ell @ r[self.R] - self.rho]]
        if self.phase:
            out.append([r[N + 6]])
        return np.concatenate(out)

    def DH(self, z, s):
        p, r, lam, beta = self.split(z)
        N = self.N
        Jp = nm.jacobian(p, lam)
        Jr = nm.jacobian(r, 0.0) + np.eye(2 * N + 1)      # h -> D^2F[r, h]
        P, R = self.P, self.R
        nP, nR = len(P), len(R)
        A = np.zeros((self.n, self.n))
        A[:nP, :nP] = Jp[np.ix_(P, P)]
        A[:nP, nP:nP + nR] = s * s * Jr[np.ix_(P, R)]
        A[:nP, nP + nR] = nm.Dabs(p)[P]
        A[nP:nP + nR, :nP] = Jr[np.ix_(R, P)]
        A[nP:nP + nR, nP:nP + nR] = Jp[np.ix_(R, R)] + s * Jr[np.ix_(R, R)]
        A[nP:nP + nR, nP + nR] = nm.Dabs(r)[R]
        A[nP + nR, nP:nP + nR] = self.ell
        if self.phase:
            q = int(np.where(R == N + 6)[0][0])
            A[nP + q, nP + nR + 1] = 1.0                  # beta sin(6u)
            A[nP + nR + 1, nP + q] = 1.0                  # b_6(r)
        return A

    def newton(self, z, s, tol=1e-14, maxit=20):
        for _ in range(maxit):
            dz = np.linalg.solve(self.DH(z, s), -self.H(z, s))
            z = z + dz
            if np.abs(dz).max() < tol:
                break
        return z, np.abs(self.H(z, s)).max()
