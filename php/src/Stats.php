<?php
// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

declare(strict_types=1);

namespace FashionablyLate;

final class Stats
{
    /** erfc after Numerical Recipes (erfcc), relative error < 1.2e-7. */
    public static function erfc(float $x): float
    {
        $z = abs($x);
        $t = 1.0 / (1.0 + 0.5 * $z);
        $ans = $t * exp(-$z * $z - 1.26551223 + $t * (1.00002368 + $t * (0.37409196 + $t * (0.09678418 +
            $t * (-0.18628806 + $t * (0.27886807 + $t * (-1.13520398 + $t * (1.48851587 +
            $t * (-0.82215223 + $t * 0.17087277)))))))));
        return $x >= 0 ? $ans : 2.0 - $ans;
    }

    /** P(Z > a), numerically stable for large a. */
    public static function normTail(float $a): float
    {
        return 0.5 * self::erfc($a / M_SQRT2);
    }

    /** Standard normal quantile function (Acklam's algorithm). */
    public static function normInv(float $p): float
    {
        static $a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
            1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
        static $b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
            6.680131188771972e+01, -1.328068155288572e+01];
        static $c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
            -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
        static $d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
            3.754408661907416e+00];
        $plow = 0.02425;
        if ($p < $plow) {
            $q = sqrt(-2.0 * log($p));
            return ((((($c[0] * $q + $c[1]) * $q + $c[2]) * $q + $c[3]) * $q + $c[4]) * $q + $c[5]) /
                (((($d[0] * $q + $d[1]) * $q + $d[2]) * $q + $d[3]) * $q + 1.0);
        }
        if ($p > 1.0 - $plow) {
            return -self::normInv(1.0 - $p);
        }
        $q = $p - 0.5;
        $r = $q * $q;
        return ((((($a[0] * $r + $a[1]) * $r + $a[2]) * $r + $a[3]) * $r + $a[4]) * $r + $a[5]) * $q /
            ((((($b[0] * $r + $b[1]) * $r + $b[2]) * $r + $b[3]) * $r + $b[4]) * $r + 1.0);
    }

    /** Draws ε ~ N(0,1) | ε > a via the inverse CDF of the upper tail. */
    public static function truncNormalAbove(float $a, Rng $rng): float
    {
        $tail = self::normTail($a);
        $u = $rng->float();
        if ($tail < 1e-12) {
            return $a - log($u) / max($a, 1e-6);
        }
        return -self::normInv($tail * $u);
    }

    public static function pinball(float $y, float $qv, float $q): float
    {
        return $y >= $qv ? $q * ($y - $qv) : (1.0 - $q) * ($qv - $y);
    }
}

/** Weighted sample of the total lead time. */
final class Dist
{
    /** @var float[] */ public array $x = [];
    /** @var float[] */ public array $w = [];
    /** @var float[] */ private array $cum = [];
    public float $ess;

    /** @param float[] $x @param float[] $w */
    public function __construct(array $x, array $w)
    {
        $idx = array_keys($x);
        usort($idx, fn(int $i, int $j) => $x[$i] <=> $x[$j]); // stable since PHP 8
        $sw = 0.0;
        $sw2 = 0.0;
        foreach ($idx as $k) {
            $this->x[] = $x[$k];
            $this->w[] = $w[$k];
            $sw += $w[$k];
            $sw2 += $w[$k] * $w[$k];
        }
        $acc = 0.0;
        foreach ($this->w as $wi) {
            $acc += $wi;
            $this->cum[] = $acc / $sw;
        }
        $this->ess = $sw * $sw / $sw2;
    }

    /** Smallest x with F(x) >= q. */
    public function quantile(float $q): float
    {
        $lo = 0;
        $hi = count($this->cum);
        $t = $q - 1e-12;
        while ($lo < $hi) {
            $mid = ($lo + $hi) >> 1;
            if ($this->cum[$mid] < $t) {
                $lo = $mid + 1;
            } else {
                $hi = $mid;
            }
        }
        return $this->x[min($lo, count($this->x) - 1)];
    }

    /** P(duration <= w). */
    public function cdf(float $w): float
    {
        $lo = 0;
        $hi = count($this->x);
        while ($lo < $hi) {
            $mid = ($lo + $hi) >> 1;
            if ($this->x[$mid] > $w) {
                $hi = $mid;
            } else {
                $lo = $mid + 1;
            }
        }
        return $lo === 0 ? 0.0 : $this->cum[$lo - 1];
    }

    /** CRPS for unweighted samples. */
    public function crps(float $y): float
    {
        $n = (float)count($this->x);
        $s1 = 0.0;
        $s2 = 0.0;
        foreach ($this->x as $i => $xi) {
            $s1 += abs($xi - $y);
            $s2 += (2.0 * ($i + 1) - $n - 1.0) * $xi;
        }
        return $s1 / $n - $s2 / ($n * $n);
    }
}
