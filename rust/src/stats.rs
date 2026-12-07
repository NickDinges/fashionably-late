// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

use crate::rng::Rng;

/// erfc after Numerical Recipes (erfcc), relative error < 1.2e-7.
pub fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let ans = t * (-z * z - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806
                        + t * (0.27886807
                            + t * (-1.13520398
                                + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp();
    if x >= 0.0 {
        ans
    } else {
        2.0 - ans
    }
}

/// P(Z > a), numerically stable for large a.
pub fn norm_tail(a: f64) -> f64 {
    0.5 * erfc(a / std::f64::consts::SQRT_2)
}

/// Standard normal quantile function (Acklam's algorithm).
pub fn norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00];
    const PLOW: f64 = 0.02425;
    if p < PLOW {
        let q = (-2.0 * p.ln()).sqrt();
        return (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    }
    if p > 1.0 - PLOW {
        return -norm_inv(1.0 - p);
    }
    let q = p - 0.5;
    let r = q * q;
    (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
        / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
}

/// Draws ε ~ N(0,1) | ε > a via the inverse CDF of the upper tail.
pub fn trunc_normal_above(a: f64, rng: &mut Rng) -> f64 {
    let tail = norm_tail(a);
    let u = rng.float();
    if tail < 1e-12 {
        return a - u.ln() / a.max(1e-6);
    }
    -norm_inv(tail * u)
}

pub fn pinball(y: f64, qv: f64, q: f64) -> f64 {
    if y >= qv {
        q * (y - qv)
    } else {
        (1.0 - q) * (qv - y)
    }
}

/// Weighted sample of the total lead time.
pub struct Dist {
    pub x: Vec<f64>,
    cum: Vec<f64>,
    pub ess: f64,
}

impl Dist {
    pub fn new(x: Vec<f64>, w: Vec<f64>) -> Self {
        let mut idx: Vec<usize> = (0..x.len()).collect();
        idx.sort_by(|&i, &j| x[i].partial_cmp(&x[j]).unwrap()); // stable
        let (mut sw, mut sw2) = (0.0, 0.0);
        let mut xs = Vec::with_capacity(x.len());
        let mut ws = Vec::with_capacity(x.len());
        for &k in &idx {
            xs.push(x[k]);
            ws.push(w[k]);
            sw += w[k];
            sw2 += w[k] * w[k];
        }
        let mut acc = 0.0;
        let cum = ws
            .iter()
            .map(|wi| {
                acc += wi;
                acc / sw
            })
            .collect();
        Dist { x: xs, cum, ess: sw * sw / sw2 }
    }

    /// Smallest x with F(x) >= q.
    pub fn quantile(&self, q: f64) -> f64 {
        let t = q - 1e-12;
        let i = self.cum.partition_point(|&c| c < t);
        self.x[i.min(self.x.len() - 1)]
    }

    /// P(duration <= w).
    pub fn cdf(&self, w: f64) -> f64 {
        let i = self.x.partition_point(|&v| v <= w);
        if i == 0 {
            0.0
        } else {
            self.cum[i - 1]
        }
    }

    /// CRPS for unweighted samples.
    pub fn crps(&self, y: f64) -> f64 {
        let n = self.x.len() as f64;
        let (mut s1, mut s2) = (0.0, 0.0);
        for (i, &xi) in self.x.iter().enumerate() {
            s1 += (xi - y).abs();
            s2 += (2.0 * (i as f64 + 1.0) - n - 1.0) * xi;
        }
        s1 / n - s2 / (n * n)
    }
}
