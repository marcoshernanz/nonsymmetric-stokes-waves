"""Polynomials in a parameter t in [-1, 1] (Chebyshev basis), in ball arithmetic.

On a segment of a branch every quantity of the proof is a polynomial in t: the center zbar(t), the
function g(t) of the preconditioner and the approximate inverse B(t) by construction, and the residual,
the operators and their products as polynomial expressions in these.  Two ways to bound such a
quantity X(t) of degree < n uniformly on [-1, 1]:

  (a) by its Chebyshev coefficients: X(t) = sum_k X_k T_k(t) with |T_k| <= 1, so
      sup_t ||X(t)|| <= sum_k ||X_k||  (ChebTrig below, for trigonometric polynomials);
  (b) by its values at the n Chebyshev points of the first kind t_j = cos((2j + 1) pi / (2n)):
      X(t) = sum_j l_j(t) X(t_j) (Lagrange), hence sup_t ||X(t)|| <= Lambda_n max_j ||X(t_j)||, where the
      Lebesgue constant satisfies Lambda_n <= (2/pi) log(n) + 1 (a bound of Rivlin, as quoted by S. J. Smith,
      Publ. Math. Debrecen 66 (2005), Section 1).

  (c) by its values at m > d Chebyshev points of the first kind, for X of degree <= d:
      sup_t ||X(t)|| <= sec(pi d / (2m)) max_j ||X(t_j)|| (Ehlich and Zeller, Math. Z. 86 (1964), Satz 2).
      Proof: take t* = cos(theta*) where ||X|| is
      largest and a functional phi of norm one with phi(X(t*)) = ||X(t*)||; P(theta) = phi(X(cos theta)) is
      a real trigonometric polynomial of degree <= d with max P = P(theta*).  By the inequality of van der
      Corput and Schaake, P'^2 + d^2 P^2 <= d^2 max |P|^2, the function arccos(P / P(theta*)) is
      d-Lipschitz, and every theta in [0, pi] is within pi/(2m) of some theta_j = (2j + 1) pi / (2m).  So
      P(theta_j) >= cos(d pi / (2m)) P(theta*) for that j.

Products of Chebyshev series use T_i T_j = (T_{i+j} + T_{|i-j|}) / 2.
"""
import numpy as np
from flint import arb

from . import mr
from .trig import Trig, lower, upper

U = mr.U


def nodes(n):
    """The n Chebyshev points of the first kind, as balls."""
    pi = arb.pi()
    return [(pi * (2 * j + 1) / (2 * n)).cos() for j in range(n)]


def nodes_float(n):
    return np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))


def lebesgue(n):
    """Upper bound for the Lebesgue constant of interpolation at n Chebyshev points of the first kind."""
    return upper(2 / arb.pi() * arb(n).log() + 1)


def sec_factor(d, m):
    """Upper bound for sec(pi d / (2m)), the factor of (c) for degree d and m > d points."""
    assert 0 <= d < m
    return upper(1 / (arb.pi() * d / (2 * m)).cos())


def uniform_factor(d, m):
    """The better of (b) and (c) for a polynomial of degree <= d known at m >= d + 1 Chebyshev points
    (for (b) the interpolant through the m points is the polynomial itself)."""
    assert m >= d + 1
    return min(lebesgue(m), sec_factor(d, m))


def T_values(t, d):
    """[T_0(t), ..., T_d(t)] for a ball t."""
    out = [arb(1), arb(t)]
    for _ in range(2, d + 1):
        out.append(2 * t * out[-1] - out[-2])
    return out[:d + 1]


def ball_to_mr(x):
    """A double m and a radius r with x contained in [m - r, m + r]."""
    m = float(x.mid())
    return m, upper(abs(x - m))


def eval_coeffs(C, t):
    """Midpoint-radius enclosure of sum_k C[k] T_k(t) for an array C of exact doubles (shape (d+1, n))
    and a ball t.  The computed sum has the error bound gamma_{d+2} sum_k |C_k| |tm_k| (an inner product
    of length d + 1), plus sum_k |C_k| tr_k for the radii of the values T_k(t).

    The three sums over k are formed by the loop below, one rounded multiplication and one rounded addition of
    arrays per step, in the order of k: no product of a library (BLAS) enters the enclosure."""
    d = C.shape[0] - 1
    T = T_values(t, d)
    C = np.asarray(C, dtype=np.float64)
    mid = np.zeros(C.shape[1:])
    s_abs = np.zeros(C.shape[1:])                   # sum_k |tm_k| |C_k|
    s_rad = np.zeros(C.shape[1:])                   # sum_k tr_k |C_k|
    for k, x in enumerate(T):
        tm, tr = ball_to_mr(x)
        a = np.abs(C[k])
        mid = mid + tm * C[k]
        s_abs = s_abs + abs(tm) * a
        s_rad = s_rad + tr * a
    rad = (mr.gamma(d + 2) * s_abs + s_rad) * mr.up(2 * d + 4) + mr.ETA
    mr.check_finite(mid, rad)
    return mid, rad


def lagrange(taus, t):
    """The Lagrange basis polynomials of the points taus (balls) at the ball t."""
    out = []
    for m, tm in enumerate(taus):
        v = arb(1)
        for k, tk in enumerate(taus):
            if k != m:
                v *= (t - tk) / (tm - tk)
        out.append(v)
    return out


def coeffs_from_values(vals):
    """Chebyshev coefficients (floating point) of the interpolant of values at the n Chebyshev points
    (the first axis of vals); used only to build centers."""
    vals = np.asarray(vals, dtype=float)
    n = vals.shape[0]
    th = np.pi * (2 * np.arange(n) + 1) / (2 * n)
    k = np.arange(n)
    Tm = np.cos(np.outer(k, th))                    # T_k(t_j)
    C = (2.0 / n) * (Tm @ vals.reshape(n, -1))
    C[0] /= 2
    return C.reshape(vals.shape)


def eval_float(C, t):
    d = C.shape[0] - 1
    th = np.arccos(np.clip(t, -1, 1))
    return np.cos(np.arange(d + 1) * th) @ C


def poly_lower_abs(c, pieces=64):
    """A lower bound for min over t in [-1, 1] of |sum_k c_k T_k(t)| (c a list of balls or doubles),
    from enclosures on `pieces` subintervals (bisected further where needed, to depth 12).  Returns 0
    if no positive bound is found."""
    c = [arb(x) for x in c]
    d = len(c) - 1

    def enc(a, b):
        t = arb((a + b) / 2, (b - a) / 2)
        T = T_values(t, d)
        return sum((ck * Tk for ck, Tk in zip(c, T)), arb(0))

    def rec(a, b, depth):
        v = enc(a, b)
        if v > 0 or v < 0:
            return lower(abs(v))
        if depth >= 12:
            return 0.0
        m = (a + b) / 2
        return min(rec(a, m, depth + 1), rec(m, b, depth + 1))

    assert pieces > 0 and pieces & (pieces - 1) == 0, "the edges of the pieces are exact doubles for powers of two"
    edges = np.linspace(-1, 1, pieces + 1)
    return min(rec(float(a), float(b), 0) for a, b in zip(edges[:-1], edges[1:]))


class ChebTrig:
    """A polynomial in t whose Chebyshev coefficients are Trig objects (or ball constants)."""

    def __init__(self, coeffs):
        self.c = list(coeffs)

    @staticmethod
    def from_arrays(C, R=None):
        """From an array of real layouts (shape (d+1, 2N+1)) of exact doubles, with optional radii."""
        return ChebTrig([Trig.from_real(C[k], None if R is None else R[k]) for k in range(C.shape[0])])

    @staticmethod
    def scalar(vals):
        """From the Chebyshev coefficients (doubles or balls) of a scalar polynomial."""
        return ChebTrig([Trig.constant(arb(v)) for v in vals])

    @property
    def deg(self):
        return len(self.c) - 1

    def __add__(self, other):
        if not isinstance(other, ChebTrig):
            other = ChebTrig([Trig.constant(arb(other))])
        n = max(len(self.c), len(other.c))
        out = []
        for k in range(n):
            if k < len(self.c) and k < len(other.c):
                out.append(self.c[k] + other.c[k])
            elif k < len(self.c):
                out.append(self.c[k])
            else:
                out.append(other.c[k])
        return ChebTrig(out)

    __radd__ = __add__

    def __neg__(self):
        return ChebTrig([-x for x in self.c])

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, ChebTrig):
            return ChebTrig([x * other for x in self.c])
        n = len(self.c) + len(other.c) - 1
        out = [None] * n
        for i, a in enumerate(self.c):
            for j, b in enumerate(other.c):
                p = a * b
                for k in (i + j, abs(i - j)):
                    q = p * arb(0.5)
                    out[k] = q if out[k] is None else out[k] + q
        return ChebTrig(out)

    __rmul__ = __mul__

    def dabs(self):
        return ChebTrig([x.dabs() for x in self.c])

    def deriv(self):
        return ChebTrig([x.deriv() for x in self.c])

    def project(self, keep):
        """Keep the modes k (real layout indices with cos/sin type) for which keep(k, type) is true."""
        return ChebTrig([x.project(keep) for x in self.c])

    def sup_norm(self, weight="Y", kmin=0):
        """Upper bound for sup over t in [-1, 1] of the norm (sum of the norms of the coefficients)."""
        s = arb(0)
        for x in self.c:
            s += arb(x.norm(weight, kmin))
        return upper(s)
