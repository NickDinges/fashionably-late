# Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

import math

_M = 0xFFFFFFFF


class Rng:
    """Marsaglia's xorshift128 – 32-bit shifts and XOR only, bit-identical to
    the PHP, Go, Rust and C# versions."""

    __slots__ = ("x", "y", "z", "w")

    def __init__(self, seed: int):
        self.x = (seed & _M) ^ 123456789
        self.y = ((seed >> 32) & _M) ^ 362436069
        self.z = 521288629
        self.w = 88675123
        for _ in range(64):
            self._next()

    def _next(self) -> int:
        t = (self.x ^ (self.x << 11)) & _M
        self.x, self.y, self.z = self.y, self.z, self.w
        w = self.w
        self.w = w ^ (w >> 19) ^ (t ^ (t >> 8))
        return self.w

    def float(self) -> float:
        """Uniform draw on (0,1) with 53-bit resolution."""
        a = self._next() >> 5
        b = self._next() >> 6
        return (a * 67108864.0 + b + 0.5) / 9007199254740992.0

    def normal(self) -> float:
        """Box-Muller, cosine branch only (always consumes two floats)."""
        u1 = self.float()
        u2 = self.float()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
