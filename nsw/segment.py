"""Floating-point preparation of the segments of the chain (centers and preconditioners as polynomials).

Invariant classes are unions of the classes of desing.class_indices, written as tuples of
(kind, modulus, residues).  A system on the classes P and R (R may be empty) with the unknowns
z = (p on P, r on R, lam[, beta]) and two parameters, s and c:

    P-part:  F(p, lam) + s^2/2 [D^2F[r, r]]_P             (+ beta sin 6u if sin 6u is in P)
    R-part:  DF(p, lam) r + s/2 [D^2F[r, r]]_R             (+ beta sin 6u if sin 6u is in R)
    ell(p + r) - c,   and b_6(p + r) = 0 with the phase condition.

Two forms of it are used on segments of the chain of bifurcations (stage = the bifurcation point):
  "desing"  P, R the classes of the stage, ell on R, c = rho fixed, s = s(t) in [-1, 1]: the
            desingularized system, whose zeros give the solutions w = p + s r;
  "orig"    P the union of the classes of the stage, R empty, c = a(t): Babenko's equation with the
            functional ell(w) = a fixed, the solution w = p.
A segment is a parameter interval [a0, a1] (of s or of a), with t in [-1, 1] the affine coordinate.  Its
center zbar(t) is the interpolant of Newton solutions at dx + 1 Chebyshev points, g(t) (dg + 1 points)
approximates 1/(lam - 2p) restricted to the class of p (the constant 1/lam if P is empty), and the
prover builds B(t) from dB + 1 points.

Usage: python -m nsw.segment STAGE N Mg OUTDIR SPEC
  SPEC is a JSON list of segments {"form": "desing" | "orig", "a0": .., "a1": .., "dx": .., "dg": .., "dB": ..};
  consecutive segments share their end points and the first one starts at the bifurcation point.  An
  "orig" segment may set "ell": "height" (the functional height6 below, from then on) with "a0": "auto":
  its value at the end of the previous segment, moved back by 1e-7 of the length of the segment so that
  the two segments overlap (the junction, nsw/verify_chain.py, needs the parameter of the end point of
  the previous segment strictly inside this one).
"""
import json
import sys
import time

import numpy as np

from . import numerics as nm
from .cheb import coeffs_from_values, eval_float, nodes_float
from .desing import class_indices, d2F

STAGES = {
    "stokes": ((), (("cos", 6, (0,)),), False),
    "p3": ((("cos", 6, (0,)),), (("cos", 6, (2, 4)),), False),
    "p36": ((("cos", 2, (0,)),), (("cos", 2, (1,)),), False),
    "p6b": ((("cos", 1, (0,)),), (("sin", 1, (0,)),), True),
    # the period doubling and the period sextupling of the Stokes waves with six crests (nsw/verify_sub.py)
    "s2": ((("cos", 6, (0,)),), (("sin", 6, (3,)),), False),
    "s6": ((("cos", 6, (0,)),), (("cos", 6, (1, 2, 3, 4, 5)),), False),
}


def height6(N):
    """w(pi/6) - w(0) = -2 sum_{j odd} a_{6j}: the height of a wave in the class cos 6k with its troughs at
    the multiples of pi/3 (a_6 < 0)."""
    ell = np.zeros(2 * N + 1)
    ell[np.arange(6, N + 1, 12)] = -2.0
    return ell


def indices(N, cls):
    out = [class_indices(N, c) for c in cls]
    return np.unique(np.concatenate(out)).astype(int) if out else np.zeros(0, dtype=int)


class System:
    def __init__(self, N, clsP, clsR, phase, ellP, ellR):
        self.N = N
        self.P = indices(N, clsP)
        self.R = indices(N, clsR)
        self.phase = phase
        self.ellP, self.ellR = ellP, ellR          # full-length vectors
        self.n = len(self.P) + len(self.R) + 1 + int(phase)
        if phase:
            self.q6 = N + 6                         # the index of sin 6u

    def split(self, z):
        N = self.N
        p, r = np.zeros(2 * N + 1), np.zeros(2 * N + 1)
        nP, nR = len(self.P), len(self.R)
        p[self.P] = z[:nP]
        r[self.R] = z[nP:nP + nR]
        lam = z[nP + nR]
        beta = z[nP + nR + 1] if self.phase else 0.0
        return p, r, lam, beta

    def pack(self, p, r, lam, beta=0.0):
        z = np.concatenate([p[self.P], r[self.R], [lam]])
        return np.concatenate([z, [beta]]) if self.phase else z

    def H(self, z, s, c):
        p, r, lam, beta = self.split(z)
        Q = d2F(r, r) if len(self.R) else 0.0
        A = nm.F(p, lam) + 0.5 * s * s * Q
        B = nm.jacobian(p, lam) @ r + 0.5 * s * Q if len(self.R) else np.zeros_like(p)
        if self.phase:
            if self.q6 in self.P:
                A[self.q6] += beta
            else:
                B[self.q6] += beta
        out = [A[self.P], B[self.R], [self.ellP @ p + self.ellR @ r - c]]
        if self.phase:
            out.append([p[self.q6] + r[self.q6]])
        return np.concatenate(out)

    def DH(self, z, s):
        p, r, lam, beta = self.split(z)
        N = self.N
        P, R = self.P, self.R
        nP, nR = len(P), len(R)
        Jp = nm.jacobian(p, lam)
        A = np.zeros((self.n, self.n))
        A[:nP, :nP] = Jp[np.ix_(P, P)]
        A[:nP, nP + nR] = nm.Dabs(p)[P]
        if nR:
            Jr = nm.jacobian(r, 0.0) + np.eye(2 * N + 1)      # h -> D^2F[r, h]
            A[:nP, nP:nP + nR] = s * s * Jr[np.ix_(P, R)]
            A[nP:nP + nR, :nP] = Jr[np.ix_(R, P)]
            A[nP:nP + nR, nP:nP + nR] = Jp[np.ix_(R, R)] + s * Jr[np.ix_(R, R)]
            A[nP:nP + nR, nP + nR] = nm.Dabs(r)[R]
        A[nP + nR, :nP] = self.ellP[P]
        A[nP + nR, nP:nP + nR] = self.ellR[R]
        if self.phase:
            allidx = np.concatenate([P, R])
            q = int(np.where(allidx == self.q6)[0][0])
            A[q, nP + nR + 1] = 1.0
            A[nP + nR + 1, q] = 1.0
        return A

    def newton(self, z, s, c, tol=1e-15, maxit=25):
        res = np.inf
        for _ in range(maxit):
            dz = np.linalg.solve(self.DH(z, s), -self.H(z, s, c))
            z = z + dz
            if np.abs(dz).max() < tol:
                break
        res = np.abs(self.H(z, s, c)).max()
        return z, res


def stage_systems(stage, N, ell, rho):
    """The desingularized and the original system of a stage, with ell (full length, on R)."""
    clsP, clsR, phase = STAGES[stage]
    zero = np.zeros(2 * N + 1)
    D = System(N, clsP, clsR, phase, zero, ell)
    O = System(N, clsP + clsR, (), phase, ell, zero)
    return D, O


def g_of(p, lam, Mg, cls, N):
    """1/(lam - 2p) with Mg modes, restricted to the class cls of p (constant if cls is empty)."""
    if not len(cls):
        g = np.zeros(2 * Mg + 1)
        g[0] = 1.0 / lam
        return g
    wg = nm.to_grid(p, nm.grid_size(max(N, Mg) * 4))
    g = nm.from_grid(1.0 / (lam - 2 * wg), Mg)
    keep = indices(Mg, cls)
    out = np.zeros_like(g)
    out[keep] = g[keep]
    return out


def start(stage, N):
    """ell (full length), rho and the solution of the desingularized system at s = 0."""
    if stage == "stokes":
        ell = np.zeros(2 * N + 1)
        ell[6] = 1.0                               # a_6(r) = rho: s is the coefficient a_6 of w = s r
        rho = 1.0
        D, _ = stage_systems(stage, N, ell, rho)
        r = np.zeros(2 * N + 1)
        r[6] = 1.0
        z = D.pack(np.zeros(2 * N + 1), r, 1.0 / 6.0)
        return ell, rho, z
    d = np.load(f"data/proof/{stage}.npz")
    p, r, lam = nm.pad(d["p"], N), nm.pad(d["r"], N), float(d["lam"])
    ell, rho = nm.pad(d["ell"], N), float(d["rho"])
    D, _ = stage_systems(stage, N, ell, rho)
    return ell, rho, D.pack(p, r, lam, 0.0)


def prepare_stage(stage, N, Mg, outdir, spec, start_point=None, extra=None):
    """The segments of SPEC from the start point (ell, rho, z) of the stage (default: start(stage, N)); the
    entries of the dict extra are added to every data file."""
    import os
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    ell, rho, z0 = start(stage, N) if start_point is None else start_point
    D, O = stage_systems(stage, N, ell, rho)
    clsP, clsR, phase = STAGES[stage]
    z, res = D.newton(z0, 0.0, rho)
    print(f"{stage}: N={N} Mg={Mg} start residual {res:.1e}  c = {np.sqrt(D.split(z)[2]):.12f}", flush=True)
    cur = ("desing", 0.0, z)                       # the last solution: form, parameter, z
    for i, sg in enumerate(spec):
        form, a1 = sg["form"], float(sg["a1"])
        if form == "orig" and cur[0] == "desing":   # w = p + s r
            p, r, lam, beta = D.split(cur[2])
            cur = ("orig", cur[1] * rho, O.pack(p + cur[1] * r, np.zeros(2 * N + 1), lam, beta))
        if sg.get("ell") == "height":
            assert form == "orig" and stage == "stokes"
            O = System(N, clsP + clsR, (), phase, height6(N), np.zeros(2 * N + 1))
            p, _, lam, beta = O.split(cur[2])
            cur = ("orig", float(O.ellP @ p), cur[2])
        S = D if form == "desing" else O
        if sg["a0"] == "auto":
            a0 = float(cur[1] - 1e-7 * (a1 - cur[1]))
            cur = (form, a0, S.newton(cur[2], 0.0, a0)[0])
        else:
            a0 = float(sg["a0"])
        assert cur[0] == form and abs(cur[1] - a0) <= 1e-12 * max(1.0, abs(a0)), (cur[:2], a0)

        def solve_at(a, zs, as_):
            # predictor: extrapolation from the two nearest computed points, then Newton in steps
            j = int(np.argmin(np.abs(np.array(as_) - a)))
            zc, ac = zs[j], as_[j]
            nstep = max(1, int(np.ceil(abs(a - ac) / (abs(a1 - a0) / 8))))
            for m in range(1, nstep + 1):
                am = ac + (a - ac) * m / nstep
                s, c = (am, rho) if form == "desing" else (0.0, am)
                zc, res = S.newton(zc, s, c)
            return zc, res

        zs, as_ = [cur[2]], [cur[1]]
        dx, dg = int(sg["dx"]), int(sg["dg"])
        tn = nodes_float(dx + 1)
        Z = []
        for t in sorted(tn):                        # march from a0 to a1
            a = a0 + (t + 1) / 2 * (a1 - a0)
            zt, res = solve_at(a, zs, as_)
            zs.append(zt)
            as_.append(a)
            Z.append((t, zt, res))
        Z.sort(key=lambda x: -x[0])                 # the order of nodes_float (t decreasing)
        Zc = coeffs_from_values([zt for _, zt, _ in Z])
        maxres = max(r for _, _, r in Z)
        # test points: interpolation error in the norm of the proof
        kk = np.maximum(nm.kvec(N), 1).astype(float)
        om = np.concatenate([kk[S.P], kk[S.R], [1.0] * (1 + int(phase))])
        err = 0.0
        for t in np.linspace(-1, 1, 7):
            a = a0 + (t + 1) / 2 * (a1 - a0)
            zt, _ = solve_at(a, zs, as_)
            err = max(err, float((np.abs(eval_float(Zc, t) - zt) * om).sum()))
        # g at dg + 1 points
        G = []
        for t in nodes_float(dg + 1):
            zt = eval_float(Zc, t)
            p, r, lam, beta = S.split(zt)
            G.append(g_of(p, lam, Mg, clsP if form == "desing" else clsP + clsR, N))
        Gc = coeffs_from_values(G)
        # centers: P and R parts in full layouts, lam, beta = 0, phase coefficient b_6 = 0 exactly
        Pc = np.zeros((dx + 1, 2 * N + 1))
        Rc = np.zeros((dx + 1, 2 * N + 1))
        Lc = np.zeros(dx + 1)
        for k in range(dx + 1):
            p, r, lam, beta = S.split(Zc[k])
            Pc[k], Rc[k], Lc[k] = p, r, lam
        if phase:
            Pc[:, N + 6] = 0.0
            Rc[:, N + 6] = 0.0
        fP = clsP if form == "desing" else clsP + clsR
        fR = clsR if form == "desing" else ()
        out = f"{outdir}/{stage}_{i:02d}.npz"
        ell_seg = ell if form == "desing" else O.ellP
        np.savez(out, stage=stage, form=form, a0=a0, a1=a1, rho=rho, ell=ell_seg, P=Pc, R=Rc, LAM=Lc, G=Gc,
                 dB=int(sg["dB"]), phase=phase, clsP=json.dumps(fP), clsR=json.dumps(fR), **(extra or {}))
        lam_a, lam_b = S.split(Z[-1][1])[2], S.split(Z[0][1])[2]
        print(f"  segment {i} {form} [{a0:.6g}, {a1:.6g}] dx={dx} dg={dg}: Newton residual {maxres:.1e}, "
              f"interpolation error {err:.2e}, c from {np.sqrt(lam_a):.10f} to {np.sqrt(lam_b):.10f}  -> {out} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        # continue from the solution at a1 (Newton from the node nearest to t = 1)
        zc, _ = solve_at(a1, zs, as_)
        cur = (form, a1, zc)


if __name__ == "__main__":
    prepare_stage(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], json.loads(sys.argv[5]))
