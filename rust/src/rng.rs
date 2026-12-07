// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

/// Marsaglia's xorshift128 – 32-bit shifts and XOR only, bit-identical to PHP and Go.
pub struct Rng {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut r = Rng {
            x: (seed as u32) ^ 123456789,
            y: ((seed >> 32) as u32) ^ 362436069,
            z: 521288629,
            w: 88675123,
        };
        for _ in 0..64 {
            r.next();
        }
        r
    }

    fn next(&mut self) -> u32 {
        let t = self.x ^ (self.x << 11);
        self.x = self.y;
        self.y = self.z;
        self.z = self.w;
        self.w = self.w ^ (self.w >> 19) ^ (t ^ (t >> 8));
        self.w
    }

    /// Uniform draw on (0,1) with 53-bit resolution.
    pub fn float(&mut self) -> f64 {
        let a = (self.next() >> 5) as f64;
        let b = (self.next() >> 6) as f64;
        (a * 67108864.0 + b + 0.5) / 9007199254740992.0
    }

    /// Box-Muller, cosine branch only (always consumes two floats).
    pub fn normal(&mut self) -> f64 {
        let u1 = self.float();
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}
