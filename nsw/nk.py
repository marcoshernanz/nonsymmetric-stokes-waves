"""Newton-Kantorovich bounds from the block decomposition of T = A0 DG(zbar) (rigorous).

The finite part F of the unknowns and the tail T (modes > N).  Given midpoint-radius enclosures of
T11 (F x F), of the blocks of T21 (tail rows x F) and of T12 (F x tail columns), weights of the norms,
v = A0 G(zbar) (its finite part and the norm of its tail part), a bound eps >= ||(T - I) h|| / ||h||
for h in the tail, and ||g||_Y (gamma = 4 ||g||_Y), block_bounds computes, with B a floating-point
inverse of T11 and z = ||I - B T11|| < 1,
  b    = ||T11^{-1}||        <= ||B|| / (1 - z),
  e21p = ||T21 T11^{-1}||    <= ||T21 B|| + ||T21|| z ||B|| / (1 - z),
  e12  = ||T11^{-1} T12||    <= ||B T12|| / (1 - z),
  sigma = max(1, e21p) eps,  s = 1 / (1 - sigma),
  kappa = max(b + (1 + e12) e21p s, (1 + e12) s)   >= ||T^{-1}||,
  x_T = s (||v_T|| + ||T21 T11^{-1} v_F||),  x_F = ||T11^{-1} v_F|| + e12 x_T,  eta = x_F + x_T,
  h = kappa gamma eta,  and if h < 1/2 the radii r = (1 - sqrt(1 - 2h)) / (kappa gamma) (existence) and
  (1 + sqrt(1 - 2h)) / (kappa gamma) (uniqueness).
The identities used: T11^{-1} = (I - E)^{-1} B with E = I - B T11, hence
T11^{-1} - B = (I - E)^{-1} E B.
"""
import hashlib
import os
import sys

import numpy as np
from flint import arb

from . import kernel
from . import mr
from . import opblocks as ob
from .trig import lower, upper

U = mr.U


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def code_record():
    """The SHA-256 checksums of nsw/kernel.c and of the source file of every module of this package that the
    running process has imported, the main program included (file names relative to nsw/).  A proving program
    takes the record when it starts and again when it writes its result (finish), so the result names every
    program file that the proof has used."""
    here = os.path.dirname(os.path.abspath(__file__))
    pkg = __name__.rsplit(".", 1)[0]
    out = {"kernel.c": sha256(os.path.join(here, "kernel.c"))}
    for name, mod in list(sys.modules.items()):
        spec = getattr(mod, "__spec__", None)
        full = spec.name if name == "__main__" and spec is not None else name
        path = getattr(mod, "__file__", None)
        if path and (full == pkg or full.startswith(pkg + ".")):
            assert os.path.dirname(os.path.abspath(path)) == here, path
            out[os.path.basename(path)] = sha256(path)
    return dict(sorted(out.items()))


def build_record():
    """The compiled matrix product (checksum of the source, compiler, options) and the versions of the
    interpreter and of the libraries of the running process."""
    import platform

    import flint

    out = dict(kernel.ident())
    out.update(threads=kernel.THREADS, optimize=sys.flags.optimize, python=platform.python_version(),
               numpy=np.__version__,
               python_flint=flint.__version__, flint=getattr(flint, "__FLINT_VERSION__", "unknown"),
               machine=platform.machine(), system=platform.system() + " " + platform.release())
    return out


def finish(res, code0):
    """Adds to the result of a proof the checksums of the programs (which must not have changed since the record
    code0 taken at the start) and the description of the build."""
    mr.check_arithmetic()
    code = code_record()
    for f, h in code0.items():
        assert code.get(f) == h, f"nsw/{f} has changed during the proof"
    res["code_sha256"] = code
    res["kernel_build"] = build_record()
    return res


def current_code(code, name=""):
    """Asserts that the checksums recorded in a result are those of the present files of nsw/, and that the
    record names the files without which no result is a certificate."""
    here = os.path.dirname(os.path.abspath(__file__))
    assert {"kernel.c", "kernel.py", "mr.py", "nk.py", "__init__.py"} <= set(code), f"{name}: incomplete record"
    for f, h in code.items():
        assert sha256(os.path.join(here, f)) == h, f"{name}: nsw/{f} has changed since the proof"


def chunks(m0, m1, size):
    out = []
    a = m0
    while a <= m1:
        out.append((a, min(a + size - 1, m1)))
        a += size
    return out


def index_in(rows, glob):
    """Positions of the block layout of rows inside the block layout of glob (rows within glob)."""
    k, t = ob.layout(*rows)
    G0, G1 = glob
    nc = G1 - G0 + 1
    return np.where(t == 0, k - G0, nc + k - max(G0, 1))


def wsum_cols(Am, Ar, wrow):
    """Upper bounds for sum_i wrow_i (|Am_ij| + Ar_ij) for every column j."""
    A = np.abs(Am) if Ar is None else np.abs(Am) + Ar
    s = (wrow[:, None] * A).sum(axis=0) * mr.up(A.shape[0] + 8) + mr.ETA
    mr.check_finite(s)
    return s


def block_bounds(T11m, T11r, wF, vF_m, vF_r, t21_blocks, t12_blocks, nvT, eps, ng, say):
    n = T11m.shape[0]
    B = np.linalg.inv(T11m)
    Cm, Cr = mr.matmul(B, None, T11m, T11r)
    Em, Er = mr.add(np.eye(n), np.zeros((n, n)), -Cm, Cr)
    del Cm, Cr
    z = mr.col_norms(Em, Er, wF, wF).max()
    del Em, Er
    nB = mr.col_norms(B, None, wF, wF).max()
    if not z < 1:
        raise ArithmeticError("||I - B T11|| is not < 1")
    say(f"||B|| <= {nB:.4e}  z = ||I - B T11|| <= {z:.3e}")
    Bv_m, Bv_r = mr.matmul(B, None, vF_m[:, None], vF_r[:, None])
    nBv = mr.col_norms(Bv_m, Bv_r, wF, np.ones(1))[0]

    # T21: tail rows, finite columns.  Column sums are accumulated over the blocks of rows.
    acc_T21B = np.zeros(n)
    acc_T21 = np.zeros(n)
    acc_T21Bv = 0.0
    nblocks = 0
    for Wm, Wr, wr in t21_blocks:
        acc_T21 += wsum_cols(Wm, Wr, wr)
        Pm, Pr = mr.matmul(Wm, Wr, B, None)
        acc_T21B += wsum_cols(Pm, Pr, wr)
        Qm, Qr = mr.matmul(Wm, Wr, Bv_m, Bv_r)
        acc_T21Bv += float(wsum_cols(Qm, Qr, wr)[0])
        nblocks += 1
        del Wm, Wr, Pm, Pr
    f = 1 + 4 * (nblocks + 4) * U       # the accumulation of nblocks nonnegative numbers
    nT21 = (acc_T21 / wF).max() * f * (1 + 2 * U)
    e21B = (acc_T21B / wF).max() * f * (1 + 2 * U)
    nT21Bv = acc_T21Bv * f
    say(f"||T21|| <= {nT21:.3e}  ||T21 B|| <= {e21B:.4f}  ||T21 B v_F|| <= {nT21Bv:.3e}")

    # T12: finite rows, tail columns.
    e12B = 0.0
    for Wm, Wr, wc in t12_blocks:
        Pm, Pr = mr.matmul(B, None, Wm, Wr)
        e12B = max(e12B, mr.col_norms(Pm, Pr, wF, wc).max())
        del Wm, Wr, Pm, Pr
    say(f"||B T12|| <= {e12B:.4f}")

    A = lambda v: arb(float(v))  # noqa: E731
    one = arb(1)
    zb = A(z)
    b = A(nB) / (one - zb)
    e21p = A(e21B) + A(nT21) * zb * A(nB) / (one - zb)
    e12 = A(e12B) / (one - zb)
    sigma = A(max(1.0, upper(e21p))) * A(eps)
    res = dict(z=float(z), norm_B=float(nB), b=upper(b), norm_T21=float(nT21), e21p=upper(e21p),
               e12=upper(e12), sigma=upper(sigma), proved=False)
    if not sigma < 1:
        say(f"sigma <= {upper(sigma):.4f} is not < 1: no proof")
        return res
    s = one / (one - sigma)
    k1 = b + (one + e12) * e21p * s
    k2 = (one + e12) * s
    kappa = A(max(upper(k1), upper(k2)))
    Tv = A(nBv) / (one - zb)
    T21Tv = A(nT21Bv) + A(nT21) * zb * A(nBv) / (one - zb)
    xT = s * (A(nvT) + T21Tv)
    xF = Tv + e12 * xT
    eta = xF + xT
    gamma = 4 * A(ng)
    kappa_u, eta_u, gamma_u = upper(kappa), upper(eta), upper(gamma)
    h = A(kappa_u) * A(gamma_u) * A(eta_u)
    ok = bool(h < arb(0.5))
    res.update(kappa=kappa_u, eta=eta_u, gamma=gamma_u, h=upper(h), proved=ok)
    if ok:
        kg = A(kappa_u) * A(gamma_u)
        disc = (one - 2 * h).sqrt()
        res["r"] = upper((one - disc) / kg)
        res["r_unique"] = lower((one + disc) / kg)
    say("kappa <= %.4e  eta <= %.4e  gamma <= %.2f  h <= %.4f  %s" % (
        kappa_u, eta_u, gamma_u, res["h"], f"r <= {res['r']:.4e}" if ok else "NOT PROVED"))
    return res
