"""Checks of the block formulas against direct products computed with the FFT (floating point).

Run: python tests/test_opblocks.py"""
import sys

import numpy as np

sys.path.insert(0, ".")
from nsw import numerics as nm, opblocks as ob  # noqa: E402


def embed(v, cols, N):
    """A vector in the block layout of cols as a real-layout vector with N modes."""
    k, t = ob.layout(*cols)
    x = np.zeros(2 * N + 1)
    for val, kk, tt in zip(v, k, t):
        x[kk if tt == 0 else N + kk] = val
    return x


def restrict(x, rows):
    N = nm.nmodes(x)
    k, t = ob.layout(*rows)
    return np.array([x[kk if tt == 0 else N + kk] if kk <= N else 0.0 for kk, tt in zip(k, t)])


def DF(w, lam, v):
    """L v = lam|D|v - v - v|D|w - w|D|v - |D|(w v), all products exact (enough modes)."""
    return lam * nm.Dabs(v) - v - nm.mul(v, nm.Dabs(w)) - nm.mul(w, nm.Dabs(v)) - nm.Dabs(nm.mul(w, v))


def main():
    rng = np.random.default_rng(3)
    M, Mg = 23, 11
    w = rng.standard_normal(2 * M + 1) * np.exp(-0.1 * nm.kvec(M))
    g = rng.standard_normal(2 * Mg + 1) * np.exp(-0.2 * nm.kvec(Mg))
    lam = 0.37
    Dw = nm.Dabs(w)
    big = 200
    worst = 0.0
    for rows, cols in [((0, 30), (0, 30)), ((31, 70), (0, 30)), ((0, 30), (31, 64)), ((5, 40), (17, 33)),
                       ((0, 0), (0, 3)), ((12, 12), (40, 41))]:
        Wm, Wr = ob.W_block(g, w, Dw, lam, rows, cols)
        for _ in range(3):
            v = rng.standard_normal(Wm.shape[1])
            x = embed(v, cols, big)
            y = nm.mul(nm.pad(g, big), DF(nm.pad(w, big), lam, x))
            y = y / np.maximum(nm.kvec(big), 1)
            ref = restrict(y, rows)
            err = np.abs(Wm @ v - ref).max() / max(1.0, np.abs(ref).max())
            worst = max(worst, err)
        assert (Wr < 1e-10 * (1 + np.abs(Wm))).all()
    # multiplication block against mult_matrix
    A = nm.mult_matrix(g, 30, 30)
    B = ob.mult_block(g, (0, 30), (0, 30))
    worst = max(worst, np.abs(A - B).max())
    print("largest relative discrepancy", worst)
    assert worst < 1e-12


if __name__ == "__main__":
    main()
