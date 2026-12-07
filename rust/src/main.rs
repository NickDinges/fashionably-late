// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

mod model;
mod rng;
mod stats;

use std::collections::HashMap;

use model::{commit_quantile, stage_index, total, Model, Options, Query, N, PROCESSES, QUEUE, STAGES};
use rng::Rng;
use stats::pinball;

const USAGE: &str = "Fashionably Late – delivery date estimator (Rust)
Copyright (c) 2026 Nick Dinges – MIT License

  gen       --n 5000 --seed 42 --out orders.csv
  backtest  --data orders.csv [--samples 2000] [--seed 7]
  predict   --data orders.csv --process SLS --partner P017 --load 0.7
            [--w 14] [--done engineering=2.1,assignment=0.8]
            [--running queue=3] [--cost-late 4 --cost-early 1]
            [--model full|partner|naive] [--n 20000] [--seed 1]
";

const VARIANTS: [(&str, Options); 3] = [
    ("naive", Options { partner: false, factor: false }),
    ("partner", Options { partner: true, factor: false }),
    ("full", Options { partner: true, factor: true }),
];

struct Args(HashMap<String, String>);

impl Args {
    fn parse(a: &[String]) -> Result<Args, String> {
        let mut m = HashMap::new();
        let mut i = 0;
        while i < a.len() {
            match (a[i].strip_prefix("--"), a.get(i + 1)) {
                (Some(k), Some(v)) => {
                    m.insert(k.to_string(), v.clone());
                }
                _ => return Err(format!("expected argument: --name value (at \"{}\")", a[i])),
            }
            i += 2;
        }
        Ok(Args(m))
    }
    fn str(&self, k: &str, def: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| def.to_string())
    }
    fn num(&self, k: &str, def: f64) -> Result<f64, String> {
        match self.0.get(k) {
            None => Ok(def),
            Some(v) => v.parse().map_err(|_| format!("--{k} is not a number")),
        }
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let result = Args::parse(argv.get(2..).unwrap_or(&[])).and_then(|a| match argv.get(1).map(String::as_str) {
        Some("gen") => cmd_gen(&a),
        Some("backtest") => cmd_backtest(&a),
        Some("predict") => cmd_predict(&a),
        Some(c) => Err(format!("unknown command \"{c}\"")),
        None => Err("no command given".into()),
    });
    if let Err(e) = result {
        eprint!("Error: {e}\n{USAGE}");
        std::process::exit(1);
    }
}

fn cmd_gen(a: &Args) -> Result<(), String> {
    let orders = model::generate(a.num("n", 5000.0)? as usize, a.num("seed", 42.0)? as u64);
    let out = a.str("out", "orders.csv");
    model::write_csv(&out, &orders)?;
    println!("wrote {} orders to {}", orders.len(), out);
    Ok(())
}

#[derive(Default)]
struct BtResult {
    cov: Vec<f64>,
    crps: f64,
    pin80: f64,
    mean80: f64,
    mean95: f64,
}

fn cmd_backtest(a: &Args) -> Result<(), String> {
    let orders = model::read_csv(&a.str("data", "orders.csv"))?;
    let (mut train, mut test) = (Vec::new(), Vec::new());
    for (i, o) in orders.into_iter().enumerate() {
        if i % 5 == 0 { test.push(o) } else { train.push(o) }
    }
    let ns = a.num("samples", 2000.0)? as usize;
    let seed = a.num("seed", 7.0)? as u64;
    let levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
    println!("Backtest: {} training orders, {} test orders, {} samples per forecast\n", train.len(), test.len(), ns);

    let mut results = Vec::new();
    let mut full = None;
    for (name, opt) in VARIANTS {
        let m = Model::fit(&train, opt);
        let mut rng = Rng::new(seed);
        let mut r = BtResult { cov: vec![0.0; levels.len()], ..Default::default() };
        for o in &test {
            let d = m.simulate(&Query::fresh(&o.process, &o.partner, o.load), ns, &mut rng);
            let y = total(&o.d);
            for (j, &q) in levels.iter().enumerate() {
                if y <= d.quantile(q) {
                    r.cov[j] += 1.0;
                }
            }
            r.crps += d.crps(y);
            r.pin80 += pinball(y, d.quantile(0.8), 0.8);
            r.mean80 += d.quantile(0.8);
            r.mean95 += d.quantile(0.95);
        }
        let nt = test.len() as f64;
        r.cov.iter_mut().for_each(|c| *c /= nt);
        r.crps /= nt;
        r.pin80 /= nt;
        r.mean80 /= nt;
        r.mean95 /= nt;
        results.push(r);
        if name == "full" {
            full = Some(m);
        }
    }
    let full = full.unwrap();

    println!("Estimated share of variance explained by the common shock (l²):");
    for s in 0..N {
        let (g, si) = (full.gamma[s], full.sigma_i[s]);
        println!("  {:<15} {:.2}", STAGES[s], g * g / (g * g + si * si));
    }
    println!("\nCalibration: share of test orders with actual duration ≤ forecast quantile");
    println!("  Target{:>7}  {:>8}  {:>7}", "naive", "partner", "full");
    for (j, q) in levels.iter().enumerate() {
        println!("  {:3.0}%  {:6.1}%  {:7.1}%  {:6.1}%", q * 100.0,
            results[0].cov[j] * 100.0, results[1].cov[j] * 100.0, results[2].cov[j] * 100.0);
    }
    println!("\n  {:<28} {:>7}  {:>8}  {:>7}", "Scores (lower is better)", "naive", "partner", "full");
    let rows: [(&str, fn(&BtResult) -> f64); 4] = [
        ("CRPS (days)", |r| r.crps),
        ("Pinball loss P80 (days)", |r| r.pin80),
        ("Mean P80 commitment (days)", |r| r.mean80),
        ("Mean P95 commitment (days)", |r| r.mean95),
    ];
    for (label, f) in rows {
        println!("  {:<28} {:7.3}  {:8.3}  {:7.3}", label, f(&results[0]), f(&results[1]), f(&results[2]));
    }
    Ok(())
}

fn parse_stage_map(s: &str) -> Result<[Option<f64>; N], String> {
    let mut out = [None; N];
    if s.is_empty() {
        return Ok(out);
    }
    for kv in s.split(',') {
        let (k, v) = kv.split_once('=').ok_or_else(|| format!("expected stage=days, got \"{kv}\""))?;
        let v: f64 = v.trim().parse().map_err(|_| format!("not a number in \"{kv}\""))?;
        out[stage_index(k.trim())?] = Some(v);
    }
    Ok(out)
}

fn cmd_predict(a: &Args) -> Result<(), String> {
    let orders = model::read_csv(&a.str("data", "orders.csv"))?;
    let variant = a.str("model", "full");
    let opt = VARIANTS
        .iter()
        .find(|(n, _)| *n == variant)
        .map(|(_, o)| *o)
        .ok_or("--model must be full, partner or naive")?;
    let process = a.str("process", "SLS").to_uppercase();
    if !PROCESSES.contains(&process.as_str()) {
        return Err(format!("--process must be one of {}", PROCESSES.join(", ")));
    }
    let mut q = Query::fresh(&process, &a.str("partner", ""), a.num("load", 0.5)?);
    q.done = parse_stage_map(&a.str("done", ""))?;
    q.running = parse_stage_map(&a.str("running", ""))?;
    for s in 0..N {
        if q.done[s].is_some() && q.running[s].is_some() {
            return Err(format!("stage {} is both done and running", STAGES[s]));
        }
    }

    let m = Model::fit(&orders, opt);
    let mut rng = Rng::new(a.num("seed", 1.0)? as u64);
    let d = m.simulate(&q, a.num("n", 20000.0)? as usize, &mut rng);

    let mut p_label = q.partner.clone();
    if opt.partner && !m.u[QUEUE].contains_key(&q.partner) {
        p_label.push_str(" (unknown → process average)");
    }
    println!("Order: {} at {}, load {:.2}, model {}", q.process, p_label, q.load, variant);
    let parts: Vec<String> = (0..N)
        .filter_map(|s| match (q.done[s], q.running[s]) {
            (Some(v), _) => Some(format!("{} done ({} d)", STAGES[s], v)),
            (_, Some(v)) => Some(format!("{} running for {} d", STAGES[s], v)),
            _ => None,
        })
        .collect();
    println!("Progress: {}", if parts.is_empty() { "not started yet".to_string() } else { parts.join(", ") });
    println!("Samples: {} (effective {:.0})", d.x.len(), d.ess);
    if d.ess < 1000.0 {
        println!("Note: few effective samples – this order is an outlier, increase --n");
    }
    println!();

    if a.0.contains_key("w") {
        let w = a.num("w", 0.0)?;
        println!("P(done within {} days) = {:.1} %", w, d.cdf(w) * 100.0);
    }
    println!("P50 = {:.1}   P80 = {:.1}   P90 = {:.1}   P95 = {:.1} days",
        d.quantile(0.5), d.quantile(0.8), d.quantile(0.9), d.quantile(0.95));
    let (cl, ce) = (a.num("cost-late", 4.0)?, a.num("cost-early", 1.0)?);
    let qs = commit_quantile(cl, ce);
    println!("Commitment (q* = {:.2} at cost late {} : early {}): {:.1} days\n", qs, cl, ce, d.quantile(qs));

    println!("Delivery probability by day:");
    let (lo, hi) = (d.quantile(0.02).floor(), d.quantile(0.99).ceil());
    let step = ((hi - lo) / 12.0).ceil().max(1.0);
    let mut w = lo;
    while w <= hi {
        let p = d.cdf(w);
        println!("  ≤ {:3.0} days  {:5.1} %  {}", w, p * 100.0, "█".repeat((p * 30.0).round() as usize));
        w += step;
    }
    Ok(())
}
