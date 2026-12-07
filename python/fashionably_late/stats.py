# Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

import bisect
import math

from .rng import Rng


def erfc(x: float) -> float:
    """erfc after Numerical Recipes (erfcc), relative error < 1.2e-7.
    Implemented identically in every language (math.erfc would differ slightly)."""
    z = abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    ans = t * math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
        t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
        t * (-0.82215223 + t * 0.17087277)))))))))
    return ans if x >= 0 else 2.0 - ans


def norm_tail(a: float) -> float:
    """P(Z > a), numerically stable for large a."""
    return 0.5 * erfc(a / math.sqrt(2.0))


_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)
_PLOW = 0.02425


def norm_inv(p: float) -> float:
    """Standard normal quantile function (Acklam's algorithm)."""
    if p < _PLOW:
        q = math.sqrt(-2.0 * math.log(p))
        return ((((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) /
                ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0))
    if p > 1.0 - _PLOW:
        return -norm_inv(1.0 - p)
    q = p - 0.5
    r = q * q
    return ((((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q /
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0))


def trunc_normal_above(a: float, rng: Rng) -> float:
    """Draws ε ~ N(0,1) | ε > a via the inverse CDF of the upper tail."""
    tail = norm_tail(a)
    u = rng.float()
    if tail < 1e-12:  # extreme tail: exponential approximation
        return a - math.log(u) / max(a, 1e-6)
    return -norm_inv(tail * u)


def pinball(y: float, qv: float, q: float) -> float:
    return q * (y - qv) if y >= qv else (1.0 - q) * (qv - y)


class Dist:
    """Weighted sample of the total lead time."""

    def __init__(self, x: list, w: list):
        idx = sorted(range(len(x)), key=x.__getitem__)  # stable
        self.x = [x[k] for k in idx]
        ws = [w[k] for k in idx]
        sw = 0.0
        sw2 = 0.0
        for wi in ws:
            sw += wi
            sw2 += wi * wi
        self.cum = []
        acc = 0.0
        for wi in ws:
            acc += wi
            self.cum.append(acc / sw)
        self.ess = sw * sw / sw2

    def quantile(self, q: float) -> float:
        """Smallest x with F(x) >= q."""
        i = bisect.bisect_left(self.cum, q - 1e-12)
        return self.x[min(i, len(self.x) - 1)]

    def cdf(self, w: float) -> float:
        """P(duration <= w)."""
        i = bisect.bisect_right(self.x, w)
        return 0.0 if i == 0 else self.cum[i - 1]

    def crps(self, y: float) -> float:
        """CRPS for unweighted samples."""
        n = float(len(self.x))
        s1 = 0.0
        s2 = 0.0
        for i, xi in enumerate(self.x):
            s1 += abs(xi - y)
            s2 += (2.0 * (i + 1) - n - 1.0) * xi
        return s1 / n - s2 / (n * n)
