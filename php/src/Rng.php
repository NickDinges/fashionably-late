<?php
// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

declare(strict_types=1);

namespace FashionablyLate;

/**
 * Marsaglia's xorshift128 – 32-bit shifts and XOR only, so it works in PHP
 * without integer overflow and is bit-identical to the Go and Rust versions.
 */
final class Rng
{
    private const M = 0xFFFFFFFF;
    private int $x;
    private int $y;
    private int $z;
    private int $w;

    public function __construct(int $seed)
    {
        $this->x = ($seed & self::M) ^ 123456789;
        $this->y = (($seed >> 32) & self::M) ^ 362436069;
        $this->z = 521288629;
        $this->w = 88675123;
        for ($i = 0; $i < 64; $i++) {
            $this->next();
        }
    }

    private function next(): int
    {
        $t = ($this->x ^ ($this->x << 11)) & self::M;
        $this->x = $this->y;
        $this->y = $this->z;
        $this->z = $this->w;
        $this->w = ($this->w ^ ($this->w >> 19) ^ ($t ^ ($t >> 8))) & self::M;
        return $this->w;
    }

    /** Uniform draw on (0,1) with 53-bit resolution. */
    public function float(): float
    {
        $a = $this->next() >> 5;
        $b = $this->next() >> 6;
        return ($a * 67108864.0 + $b + 0.5) / 9007199254740992.0;
    }

    /** Box-Muller, cosine branch only (always consumes two floats). */
    public function normal(): float
    {
        $u1 = $this->float();
        $u2 = $this->float();
        return sqrt(-2.0 * log($u1)) * cos(2.0 * M_PI * $u2);
    }
}
