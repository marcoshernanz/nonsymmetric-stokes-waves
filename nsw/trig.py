"""Real trigonometric polynomials with ball coefficients (python-flint, 128 bits).

A real function f(u) = a_0 + sum_k a_k cos(k u) + b_k sin(k u) with |k| <= n is stored through its
complex coefficients c_k = (a_k - i b_k)/2, c_{-k} = conj(c_k), as the polynomial
P(z) = sum_{k=-n}^{n} c_k z^{k+n} with complex ball coefficients.  Products of functions are products
of polynomials, and arb encloses every coefficient of the exact product.  Since the functions are
real, the coefficients with k >= 0 determine everything: to_mr reads a_k = 2 Re c_k and
b_k = -2 Im c_k from those, and any enclosure of the true c_k is valid.
"""
import numpy as np
from flint import acb, acb_poly, arb, ctx

from . import mr

ctx.prec = 128


class Trig:
    def __init__(self, P, n):
        self.P = P
        self.n = n

    @staticmethod
    def from_real(x, r=None):
        """From the real layout [a_0, a_1..a_N, b_1..b_N] of exact doubles, with optional radii r."""
        N = (len(x) - 1) // 2
        if r is None:
            r = np.zeros_like(x)
        a, b = x[1:N + 1], x[N + 1:]
        ra, rb = r[1:N + 1], r[N + 1:]
        ha = [arb(float(a[k]), float(ra[k])) / 2 for k in range(N)]     # halved as balls: exact for every double
        hb = [arb(float(b[k]), float(rb[k])) / 2 for k in range(N)]
        pos = [acb(ha[k], -hb[k]) for k in range(N)]
        neg = [acb(ha[k], hb[k]) for k in range(N)]
        co = neg[::-1] + [acb(arb(float(x[0]), float(r[0])))] + pos
        return Trig(acb_poly(co), N)

    @staticmethod
    def constant(c):
        return Trig(acb_poly([acb(c)]), 0)

    def coeffs(self):
        """List of the 2n+1 coefficients c_{-n}..c_n."""
        P = self.P
        return [P[i] for i in range(2 * self.n + 1)]

    def _shift(self, m):
        """The same function stored with m >= n modes."""
        if m == self.n:
            return self.P
        return self.P * acb_poly([0] * (m - self.n) + [1])

    def __mul__(self, other):
        if not isinstance(other, Trig):
            return Trig(self.P * acb(other), self.n)
        return Trig(self.P * other.P, self.n + other.n)

    __rmul__ = __mul__

    def __add__(self, other):
        if not isinstance(other, Trig):
            other = Trig.constant(other)
        m = max(self.n, other.n)
        return Trig(self._shift(m) + other._shift(m), m)

    __radd__ = __add__

    def __neg__(self):
        return Trig(-self.P, self.n)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def _mapk(self, fn):
        co = self.coeffs()
        return Trig(acb_poly([fn(k - self.n, c) for k, c in enumerate(co)]), self.n)

    def dabs(self):
        """|D| f, the Fourier multiplier |k|."""
        return self._mapk(lambda k, c: c * abs(k))

    def deriv(self):
        """f', the multiplier i k."""
        return self._mapk(lambda k, c: c * acb(0, k))

    def to_mr(self, N=None):
        """Midpoint-radius doubles (mid, rad) of the real layout with N modes (default n); the modes
        above N are dropped (use tail_norm for them)."""
        if N is None:
            N = self.n
        co = self.coeffs()
        n = self.n
        re = [co[n].real]
        a, b = [], []
        for k in range(1, N + 1):
            if k <= n:
                a.append(2 * co[n + k].real)
                b.append(-2 * co[n + k].imag)
            else:
                a.append(arb(0))
                b.append(arb(0))
        return mr.from_arb(re + a + b)

    def norm(self, weight="Y", kmin=0):
        """Upper bound (a double) for sum over k >= kmin of w_k (|a_k| + |b_k|) (|a_0| for k = 0),
        with w_k = 1 (weight "Y") or w_k = max(k, 1) (weight "X")."""
        co = self.coeffs()
        n = self.n
        s = arb(0)
        for k in range(kmin, n + 1):
            c = co[n + k]
            if k == 0:
                t = c.real.abs_upper()
            else:
                t = 2 * (c.real.abs_upper() + c.imag.abs_upper())
            if weight == "X":
                t = t * max(k, 1)
            s += t
        return upper(s)

    def project(self, keep):
        """The part with the modes k >= 0 and types t (0 = cos, 1 = sin) for which keep(k, t) is true:
        the cosine part of mode k has c_{+-k} = Re c_k, the sine part c_{+-k} = +-i Im c_k."""
        co = self.coeffs()
        n = self.n
        new = []
        for i, c in enumerate(co):
            k = abs(i - n)
            re = c.real if keep(k, 0) else arb(0)
            im = c.imag if (k > 0 and keep(k, 1)) else arb(0)
            new.append(acb(re, im))
        return Trig(acb_poly(new), n)

    def norm_minus_const(self, const):
        """Upper bound for ||f - const||_Y."""
        return (self - const).norm("Y")


def upper(x):
    """A double >= every point of the ball x (arb comparisons are true only when certain)."""
    x = arb(x)
    d = float(x.mid()) + float(x.rad())
    while not (arb(d) >= x):
        d = float(np.nextafter(d, np.inf))
    return d


def lower(x):
    """A double <= every point of the ball x."""
    x = arb(x)
    d = float(x.mid()) - float(x.rad())
    while not (arb(d) <= x):
        d = float(np.nextafter(d, -np.inf))
    return d
