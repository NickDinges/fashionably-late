// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

namespace FashionablyLate;

/// <summary>
/// Marsaglia's xorshift128 – 32-bit shifts and XOR only, bit-identical to the
/// PHP, Go, Rust and Python versions.
/// </summary>
public sealed class Rng
{
    private uint _x, _y, _z, _w;

    public Rng(ulong seed)
    {
        _x = (uint)seed ^ 123456789u;
        _y = (uint)(seed >> 32) ^ 362436069u;
        _z = 521288629u;
        _w = 88675123u;
        for (var i = 0; i < 64; i++) Next();
    }

    private uint Next()
    {
        var t = _x ^ (_x << 11);
        _x = _y;
        _y = _z;
        _z = _w;
        _w = _w ^ (_w >> 19) ^ (t ^ (t >> 8));
        return _w;
    }

    /// <summary>Uniform draw on (0,1) with 53-bit resolution.</summary>
    public double Float()
    {
        double a = Next() >> 5;
        double b = Next() >> 6;
        return (a * 67108864.0 + b + 0.5) / 9007199254740992.0;
    }

    /// <summary>Box-Muller, cosine branch only (always consumes two floats).</summary>
    public double Normal()
    {
        var u1 = Float();
        var u2 = Float();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
