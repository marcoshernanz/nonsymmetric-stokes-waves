"""Follow the non-symmetric branch P-6a from the symmetry-breaking point P6b (floating point).

System: F(x, lam) + beta w'_* = 0 on all modes, phase condition b_6 = 0, pseudo-arclength with an
adaptive step.  Usage: python experiments/follow_p6a.py chain.npz out.npz nsteps ds dsmax
"""
import sys
import time

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, branch as br  # noqa: E402


def asymmetry(x):
    """min over the 12 centers u0 in (pi/6)Z of the l2 norm of the odd part of w about u0,
    and the minimizing u0.  With b_6 = 0 every center of symmetry lies in (pi/6)Z."""
    N = nm.nmodes(x)
    c = nm.to_complex(x)[N + 1:]
    k = np.arange(1, N + 1)
    best = None
    for m in range(12):
        u0 = m * np.pi / 6
        a = np.sqrt(np.sum(np.abs((c * np.exp(1j * k * u0)).imag) ** 2))
        if best is None or a < best[0]:
            best = (a, u0)
    return best


def main(chain, out, nsteps, ds, dsmax):
    d = np.load(chain)
    x6b, lam6b, chi = d["x6b"], float(d["lam6b"]), d["chi6b"]
    N = nm.nmodes(x6b)
    All = np.arange(2 * N + 1)
    dw = nm.deriv(x6b)
    e6 = np.zeros(2 * N + 1)
    e6[N + 6] = 1.0
    cons = [(e6, 0.0, 0.0)]
    s0 = 2e-5
    xa, la, ba, _ = br.newton(x6b + s0 * chi, lam6b, All, [(e6, 0.0, 0.0), (chi, 0.0, chi @ x6b + s0)],
                              psi=dw)
    xb, lb, bb, _ = br.newton(x6b + 2 * s0 * chi, lam6b, All, [(e6, 0.0, 0.0), (chi, 0.0, chi @ x6b + 2 * s0)],
                              psi=dw)
    C = br.Continuation(xb, lb, All, cons, psi=dw, beta=bb)
    t = C.pack(xb, lb, bb) - C.pack(xa, la, ba)
    t /= np.linalg.norm(t)
    t = C.tangent(C.z, prev=t)
    rec = []
    t0 = time.time()
    it = 0
    while it < nsteps:
        z, tt, ok, r, its = C.step(ds, t)
        if ok:
            tn = C.tangent(z, prev=tt)
            # reject a step whose tangent turns too much (a jump to another branch)
            if tn @ tt < 0.98:
                ok = False
        if not ok:
            ds /= 2
            if ds < 1e-8:
                print("step too small; stop", flush=True)
                break
            continue
        C.z = z
        t = tn
        x, lam, beta = C.unpack(z)
        a, u0 = asymmetry(x)
        cr = nm.crest_heights(x, 6)
        Q = [1 + h - lam / 2 for _, h in cr]
        rec.append(dict(lam=lam, beta=beta, asym=a, u0=u0, Q=Q, x=x))
        print(f"{it:4d} ds={ds:.1e} its={its} c={np.sqrt(lam):.8f} beta={beta:+.0e} asym={a:.3e}@{u0 / np.pi * 6:.0f} "
              f"tail={np.abs(nm.to_complex(x)[-20:]).max():.1e} n={len(Q)} Q=" +
              " ".join(f"{q:.5f}" for q in Q) + f" [{time.time() - t0:.0f}s]", flush=True)
        if its <= 3:
            ds = min(1.5 * ds, dsmax)
        it += 1
        if it % 20 == 0:
            np.savez(out, lam=[r["lam"] for r in rec], asym=[r["asym"] for r in rec],
                     X=np.array([r["x"] for r in rec]), beta=[r["beta"] for r in rec])
    np.savez(out, lam=[r["lam"] for r in rec], asym=[r["asym"] for r in rec],
             X=np.array([r["x"] for r in rec]), beta=[r["beta"] for r in rec])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]))
