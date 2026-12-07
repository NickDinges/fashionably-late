// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;

use crate::rng::Rng;
use crate::stats::{norm_tail, trunc_normal_above, Dist};

// ---------------------------------------------------------------- process

pub const STAGES: [&str; 8] = ["engineering", "assignment", "queue", "manufacturing",
    "postprocessing", "qa", "docs", "shipping"];
pub const N: usize = 8;
pub const QUEUE: usize = 2;
pub const MANUF: usize = 3;
pub const PROCESSES: [&str; 4] = ["SLS", "MJF", "FDM", "METAL"];
/// Stages whose duration depends strongly on the individual manufacturing partner.
const PARTNER_STAGE: [bool; N] = [false, false, true, true, false, false, false, false];

/// Everything is sequential except QA and documentation/certificates, which run in parallel (→ maximum).
pub fn total(d: &[f64; N]) -> f64 {
    d[0] + d[1] + d[2] + d[3] + d[4] + d[5].max(d[6]) + d[7]
}

pub fn stage_index(name: &str) -> Result<usize, String> {
    STAGES.iter().position(|s| *s == name).ok_or_else(|| format!("unknown stage \"{name}\""))
}

// ---------------------------------------------------------------- data

#[derive(Clone)]
pub struct Order {
    pub id: String,
    pub process: String,
    pub partner: String,
    pub load: f64,
    pub d: [f64; N],
}

// ------------------------------------------- synthetic ground truth (generator)

fn truth_median(process: &str) -> [f64; N] {
    //          eng assign queue manuf post qa  docs ship
    match process {
        "SLS" => [2.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.5, 3.0],
        "MJF" => [2.0, 1.0, 3.0, 1.5, 1.0, 1.0, 1.5, 3.0],
        "FDM" => [2.0, 1.0, 3.0, 1.0, 0.5, 1.0, 1.5, 3.0],
        _ => [2.0, 1.0, 3.0, 5.0, 4.0, 1.0, 1.5, 3.0],
    }
}
const TRUTH_LOAD_SLOPE: [f64; N] = [0.0, 0.0, 1.5, 0.3, 0.0, 0.0, 0.0, 0.0];
const TRUTH_SIGMA: [f64; N] = [0.5, 0.6, 0.5, 0.35, 0.45, 0.4, 0.7, 0.4];
const TRUTH_GAMMA: [f64; N] = [0.1, 0.1, 0.4, 0.3, 0.25, 0.1, 0.05, 0.3];
const N_PARTNERS: usize = 450;

pub fn generate(n: usize, seed: u64) -> Vec<Order> {
    let mut rng = Rng::new(seed);
    let mut ps = Vec::with_capacity(N_PARTNERS);
    for _ in 0..N_PARTNERS {
        let proc_ = PROCESSES[(rng.float() * 4.0) as usize];
        let uq = 0.4 * rng.normal();
        let um = 0.25 * rng.normal();
        ps.push((proc_, uq, um));
    }
    // Long tail: a few partners get many orders, most get only a few.
    let mut cum = Vec::with_capacity(N_PARTNERS);
    let mut acc = 0.0;
    for k in 0..N_PARTNERS {
        acc += 1.0 / ((k + 1) as f64).powf(0.8);
        cum.push(acc);
    }
    (0..n)
        .map(|i| {
            let u = rng.float() * acc;
            let mut k = 0;
            while cum[k] < u {
                k += 1;
            }
            let (proc_, uq, um) = ps[k];
            let load = 0.1 + 0.85 * rng.float();
            let z = rng.normal(); // common shock of the order
            let med = truth_median(proc_);
            let mut d = [0.0; N];
            for s in 0..N {
                let mut mu = med[s].ln() + TRUTH_LOAD_SLOPE[s] * (load - 0.5);
                if s == QUEUE {
                    mu += uq;
                } else if s == MANUF {
                    mu += um;
                }
                d[s] = round4((mu + TRUTH_GAMMA[s] * z + TRUTH_SIGMA[s] * rng.normal()).exp());
            }
            Order {
                id: format!("A{:05}", i + 1),
                process: proc_.to_string(),
                partner: format!("P{:03}", k + 1),
                load: round4(load),
                d,
            }
        })
        .collect()
}

fn round4(x: f64) -> f64 {
    format!("{x:.4}").parse().unwrap()
}

pub fn write_csv(path: &str, orders: &[Order]) -> Result<(), String> {
    let mut f = fs::File::create(path).map_err(|e| format!("cannot write {path}: {e}"))?;
    let mut out = String::from("order_id,process,partner,load,");
    out.push_str(&STAGES.join(","));
    out.push('\n');
    for o in orders {
        out.push_str(&format!("{},{},{},{:.4}", o.id, o.process, o.partner, o.load));
        for v in &o.d {
            out.push_str(&format!(",{v:.4}"));
        }
        out.push('\n');
    }
    f.write_all(out.as_bytes()).map_err(|e| e.to_string())
}

pub fn read_csv(path: &str) -> Result<Vec<Order>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut out = Vec::new();
    for (ln, line) in text.lines().enumerate().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let r: Vec<&str> = line.split(',').collect();
        if r.len() < 4 + N {
            return Err(format!("line {}: too few columns", ln + 1));
        }
        let num = |s: &str| s.trim().parse::<f64>().map_err(|_| format!("line {}: not a number \"{s}\"", ln + 1));
        let mut d = [0.0; N];
        for s in 0..N {
            d[s] = num(r[4 + s])?;
        }
        out.push(Order {
            id: r[0].to_string(),
            process: r[1].to_string(),
            partner: r[2].to_string(),
            load: num(r[3])?,
            d,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------- model
//
// log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε
//   z ~ N(0,1) shared by all stages of an order, ε ~ N(0,1) per stage.

#[derive(Clone, Copy)]
pub struct Options {
    pub partner: bool,
    pub factor: bool,
}

pub struct Model {
    pub a: Vec<HashMap<String, f64>>,
    pub b: [f64; N],
    pub u: Vec<HashMap<String, f64>>,
    pub gamma: [f64; N],   // loading on the common shock
    pub sigma_i: [f64; N], // idiosyncratic spread
}

impl Model {
    pub fn mu(&self, s: usize, process: &str, partner: &str, load: f64) -> f64 {
        self.a[s].get(process).copied().unwrap_or(0.0)
            + self.b[s] * load
            + self.u[s].get(partner).copied().unwrap_or(0.0)
    }

    pub fn fit(orders: &[Order], opt: Options) -> Model {
        let n = orders.len();
        let mut m = Model {
            a: vec![HashMap::new(); N],
            b: [0.0; N],
            u: vec![HashMap::new(); N],
            gamma: [0.0; N],
            sigma_i: [0.0; N],
        };
        let mut res = vec![[0.0f64; N]; n];

        for s in 0..N {
            // 1) baseline per process + shared load slope (within OLS)
            let y: Vec<f64> = orders.iter().map(|o| o.d[s].max(1e-4).ln()).collect();
            let mut grp: BTreeMap<&str, (f64, f64, f64)> = BTreeMap::new(); // ΣL, ΣY, n
            for (i, o) in orders.iter().enumerate() {
                let g = grp.entry(&o.process).or_default();
                g.0 += o.load;
                g.1 += y[i];
                g.2 += 1.0;
            }
            let (mut sxy, mut sxx) = (0.0, 0.0);
            for (i, o) in orders.iter().enumerate() {
                let g = grp[o.process.as_str()];
                let dl = o.load - g.0 / g.2;
                sxy += dl * (y[i] - g.1 / g.2);
                sxx += dl * dl;
            }
            m.b[s] = if sxx > 0.0 { sxy / sxx } else { 0.0 };
            for (p, g) in &grp {
                m.a[s].insert(p.to_string(), (g.1 - m.b[s] * g.0) / g.2);
            }
            for (i, o) in orders.iter().enumerate() {
                res[i][s] = y[i] - m.a[s][&o.process] - m.b[s] * o.load;
            }

            // 2) partner effects with shrinkage (empirical Bayes, partial pooling)
            if opt.partner && PARTNER_STAGE[s] {
                let mut pg: BTreeMap<&str, (f64, f64)> = BTreeMap::new(); // Σr, n
                for (i, o) in orders.iter().enumerate() {
                    let g = pg.entry(&o.partner).or_default();
                    g.0 += res[i][s];
                    g.1 += 1.0;
                }
                let mut ssw = 0.0;
                for (i, o) in orders.iter().enumerate() {
                    let g = pg[o.partner.as_str()];
                    let d = res[i][s] - g.0 / g.1;
                    ssw += d * d;
                }
                let k = pg.len() as f64;
                let sig_w2 = ssw / (n as f64 - k).max(1.0);
                let (mut mm2, mut inv) = (0.0, 0.0);
                for g in pg.values() {
                    let mk = g.0 / g.1;
                    mm2 += mk * mk;
                    inv += 1.0 / g.1;
                }
                let tau2 = (mm2 / k - sig_w2 * inv / k).max(1e-6);
                for (p, g) in &pg {
                    let mk = g.0 / g.1;
                    m.u[s].insert(p.to_string(), mk * tau2 / (tau2 + sig_w2 / g.1));
                }
                for (i, o) in orders.iter().enumerate() {
                    res[i][s] -= m.u[s][&o.partner];
                }
            }
        }

        // 3) spread per stage and one-factor model for the correlation
        let mut sd = [0.0; N];
        for s in 0..N {
            sd[s] = (res.iter().map(|r| r[s] * r[s]).sum::<f64>() / n as f64).sqrt();
        }
        let mut corr = [[0.0; N]; N];
        for s in 0..N {
            for t in 0..N {
                let c: f64 = res.iter().map(|r| r[s] * r[t]).sum();
                corr[s][t] = c / n as f64 / (sd[s] * sd[t]);
            }
        }
        for s in 0..N {
            let mut l2 = 0.0;
            if opt.factor {
                // Spearman: c_st = l_s·l_t ⇒ l_s² = Σ_{t≠u} c_st·c_su / Σ_{t≠u} c_tu (t,u ≠ s)
                let (mut row_sum, mut row_sq, mut den) = (0.0, 0.0, 0.0);
                for t in (0..N).filter(|&t| t != s) {
                    row_sum += corr[s][t];
                    row_sq += corr[s][t] * corr[s][t];
                    for u in (0..N).filter(|&u| u != s && u != t) {
                        den += corr[t][u];
                    }
                }
                if den > 0.0 {
                    l2 = ((row_sum * row_sum - row_sq) / den).clamp(0.0, 0.95);
                }
            }
            m.gamma[s] = l2.sqrt() * sd[s];
            m.sigma_i[s] = (1.0 - l2).sqrt() * sd[s];
        }
        m
    }

    /// Draws n total lead times from order start. Completed stages shift the posterior
    /// of the common shock; running stages are drawn truncated and weighted by
    /// likelihood weighting.
    pub fn simulate(&self, q: &Query, n: usize, rng: &mut Rng) -> Dist {
        let mut mu = [0.0; N];
        for s in 0..N {
            mu[s] = self.mu(s, &q.process, &q.partner, q.load);
        }
        let (mut prec, mut num) = (1.0, 0.0);
        for s in 0..N {
            if let (Some(d), true) = (q.done[s], self.sigma_i[s] > 0.0) {
                let r = d.max(1e-4).ln() - mu[s];
                let v = self.sigma_i[s] * self.sigma_i[s];
                prec += self.gamma[s] * self.gamma[s] / v;
                num += self.gamma[s] * r / v;
            }
        }
        let (z_mean, z_sd) = (num / prec, 1.0 / prec.sqrt());

        let mut x = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            let z = z_mean + z_sd * rng.normal();
            let mut wt = 1.0;
            let mut d = [0.0; N];
            for s in 0..N {
                let loc = mu[s] + self.gamma[s] * z;
                d[s] = if let Some(v) = q.done[s] {
                    v
                } else if let Some(t) = q.running[s] {
                    let a = (t.max(1e-4).ln() - loc) / self.sigma_i[s];
                    wt *= norm_tail(a);
                    (loc + self.sigma_i[s] * trunc_normal_above(a, rng)).exp().max(t)
                } else {
                    (loc + self.sigma_i[s] * rng.normal()).exp()
                };
            }
            x.push(total(&d));
            w.push(wt);
        }
        Dist::new(x, w)
    }
}

pub struct Query {
    pub process: String,
    pub partner: String,
    pub load: f64,
    pub done: [Option<f64>; N],    // completed stages: actual duration
    pub running: [Option<f64>; N], // running stages: days elapsed so far
}

impl Query {
    pub fn fresh(process: &str, partner: &str, load: f64) -> Query {
        Query { process: process.into(), partner: partner.into(), load, done: [None; N], running: [None; N] }
    }
}

/// Newsvendor quantile q* = c_late / (c_late + c_early).
pub fn commit_quantile(cost_late: f64, cost_early: f64) -> f64 {
    cost_late / (cost_late + cost_early)
}
