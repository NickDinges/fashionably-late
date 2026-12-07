// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

namespace FashionablyLate;

public static class Stats
{
    /// <summary>erfc after Numerical Recipes (erfcc), relative error &lt; 1.2e-7.</summary>
    public static double Erfc(double x)
    {
        var z = Math.Abs(x);
        var t = 1.0 / (1.0 + 0.5 * z);
        var ans = t * Math.Exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
            t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
            t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? ans : 2.0 - ans;
    }

    /// <summary>P(Z &gt; a), numerically stable for large a.</summary>
    public static double NormTail(double a) => 0.5 * Erfc(a / Math.Sqrt(2.0));

    private static readonly double[] A = { -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    private static readonly double[] B = { -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01 };
    private static readonly double[] C = { -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    private static readonly double[] D = { 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00 };
    private const double PLow = 0.02425;

    /// <summary>Standard normal quantile function (Acklam's algorithm).</summary>
    public static double NormInv(double p)
    {
        if (p < PLow)
        {
            var q = Math.Sqrt(-2.0 * Math.Log(p));
            return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) /
                   ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
        }
        if (p > 1.0 - PLow) return -NormInv(1.0 - p);
        var qq = p - 0.5;
        var r = qq * qq;
        return (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * qq /
               (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0);
    }

    /// <summary>Draws ε ~ N(0,1) | ε &gt; a via the inverse CDF of the upper tail.</summary>
    public static double TruncNormalAbove(double a, Rng rng)
    {
        var tail = NormTail(a);
        var u = rng.Float();
        if (tail < 1e-12) return a - Math.Log(u) / Math.Max(a, 1e-6); // extreme tail: exponential approximation
        return -NormInv(tail * u);
    }

    public static double Pinball(double y, double qv, double q) =>
        y >= qv ? q * (y - qv) : (1.0 - q) * (qv - y);
}

/// <summary>Weighted sample of the total lead time.</summary>
public sealed class Dist
{
    public readonly double[] X;
    private readonly double[] _cum;
    public readonly double Ess;

    public Dist(double[] x, double[] w)
    {
        var idx = Enumerable.Range(0, x.Length).OrderBy(i => x[i]).ToArray(); // stable
        X = new double[x.Length];
        _cum = new double[x.Length];
        double sw = 0, sw2 = 0;
        for (var i = 0; i < idx.Length; i++)
        {
            X[i] = x[idx[i]];
            sw += w[idx[i]];
            sw2 += w[idx[i]] * w[idx[i]];
        }
        double acc = 0;
        for (var i = 0; i < idx.Length; i++)
        {
            acc += w[idx[i]];
            _cum[i] = acc / sw;
        }
        Ess = sw * sw / sw2;
    }

    /// <summary>Smallest x with F(x) &gt;= q.</summary>
    public double Quantile(double q)
    {
        var t = q - 1e-12;
        int lo = 0, hi = _cum.Length;
        while (lo < hi)
        {
            var mid = (lo + hi) >> 1;
            if (_cum[mid] < t) lo = mid + 1; else hi = mid;
        }
        return X[Math.Min(lo, X.Length - 1)];
    }

    /// <summary>P(duration &lt;= w).</summary>
    public double Cdf(double w)
    {
        int lo = 0, hi = X.Length;
        while (lo < hi)
        {
            var mid = (lo + hi) >> 1;
            if (X[mid] > w) hi = mid; else lo = mid + 1;
        }
        return lo == 0 ? 0.0 : _cum[lo - 1];
    }

    /// <summary>CRPS for unweighted samples.</summary>
    public double Crps(double y)
    {
        double n = X.Length, s1 = 0, s2 = 0;
        for (var i = 0; i < X.Length; i++)
        {
            s1 += Math.Abs(X[i] - y);
            s2 += (2.0 * (i + 1) - n - 1.0) * X[i];
        }
        return s1 / n - s2 / (n * n);
    }
}
