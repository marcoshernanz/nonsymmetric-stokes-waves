"""Matrix product for the rigorous bounds: a short C routine of this repository (kernel.c)
instead of the BLAS behind numpy.

The error bounds of mr.py assume that every entry of a computed product is a sum of the n products
a_ik b_kj added in some order.  This cannot be checked for a closed BLAS, and it is false for
algorithms of Strassen type.  kernel.c computes every entry by the loop c <- c + a_ik * b_kj for
k = 0, ..., n-1 in this order (one fused multiply-add per step on arm64), so the assumption can be
read off the source.  The library is compiled on first use with the C compiler of the system
and without any option that permits reassociation.

matmul(A, B) is used by mr.matmul for all three products of an enclosure.  Products in the
non-rigorous parts of the programs (approximate inverses, singular vectors) still use numpy."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "kernel.c")
CC = os.environ.get("NSW_CC", "cc")
# -ffp-contract=on lets the compiler fuse a product with the following addition in the portable
# branch, which the error bound allows.  No fast-math.
CFLAGS = ["-O3", "-std=c99", "-fno-fast-math", "-ffp-contract=on", "-shared", "-fPIC"]

_fn = None
_ident = None


def _build(src, lib):
    """Compiles the source text src (bytes) to the library file lib."""
    with tempfile.TemporaryDirectory() as tmpdir:
        csrc = os.path.join(tmpdir, "kernel.c")
        with open(csrc, "wb") as fh:
            fh.write(src)
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=_HERE)
        os.close(fd)
        try:
            subprocess.run([CC] + CFLAGS + ["-o", tmp, csrc], check=True)
            os.replace(tmp, lib)           # atomic, so that two processes can build at once
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


def _load():
    """Loads the library that belongs to the source as it is read here, once per process.  The file
    name of the library contains the hash of the source, the compiler and the flags, so a library
    built from another source is never used, and ident() describes the library that is loaded."""
    global _fn, _ident
    if _fn is None:
        with open(_SRC, "rb") as fh:
            src = fh.read()
        sha = hashlib.sha256(src).hexdigest()
        try:
            cc = subprocess.run([CC, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
        except Exception:
            cc = "unknown"
        flags = " ".join(CFLAGS)
        tag = hashlib.sha256((sha + "|" + cc + "|" + flags).encode()).hexdigest()[:16]
        lib_path = os.path.join(_HERE, "_kernel_%s.so" % tag)
        if not os.path.exists(lib_path):
            _build(src, lib_path)
        lib = ctypes.CDLL(lib_path)
        f = lib.nsw_matmul
        dp = ctypes.POINTER(ctypes.c_double)
        f.argtypes = [dp, dp, dp, ctypes.c_long, ctypes.c_long, ctypes.c_long]
        f.restype = ctypes.c_int
        _ident = {"source_sha256": sha, "compiler": cc, "flags": flags}
        _fn = f
    return _fn


THREADS = int(os.environ.get("NSW_THREADS", "6"))


def matmul(A, B):
    """A @ B for real double arrays, A of shape (m, n) and B of shape (n, p) or (n,).  Large products
    are split into blocks of rows of A computed in parallel threads; every entry is still computed
    by the loop of kernel.c, so the result does not depend on the number of threads."""
    if A.ndim == 2 and A.shape[0] >= 2 * THREADS and A.shape[0] * A.shape[1] * (B.shape[1] if B.ndim == 2 else 1) > 1e8:
        _load()
        blocks = [b for b in _row_blocks(A.shape[0], THREADS) if len(b)]
        with ThreadPoolExecutor(THREADS) as ex:
            parts = list(ex.map(lambda b: _matmul1(A[b[0]:b[-1] + 1], B), blocks))
        return np.concatenate(parts, axis=0)
    return _matmul1(A, B)


def _row_blocks(m, t):
    return [list(range(m * i // t, m * (i + 1) // t)) for i in range(t)]


def _matmul1(A, B):
    f = _load()
    if np.iscomplexobj(A) or np.iscomplexobj(B):
        raise TypeError("nsw_matmul is for real matrices")
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim not in (1, 2) or A.shape[1] != B.shape[0]:
        raise ValueError("shapes %s and %s" % (A.shape, B.shape))
    m, n = A.shape
    p = B.shape[1] if B.ndim == 2 else 1
    C = np.empty((m, p), dtype=np.float64)
    dp = ctypes.POINTER(ctypes.c_double)
    if f(A.ctypes.data_as(dp), B.ctypes.data_as(dp), C.ctypes.data_as(dp), m, n, p) != 0:
        raise MemoryError("nsw_matmul: no memory for the work space")
    return C if B.ndim == 2 else C[:, 0]


def ident():
    """Source hash, compiler and flags of the library that this process has loaded, recorded in the
    output of the programs."""
    _load()
    return dict(_ident)
