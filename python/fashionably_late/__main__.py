# Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

import math
import sys

from .model import (N, PROCESSES, QUEUE, STAGES, Model, Query, commit_quantile,
                    generate, read_csv, stage_index, total, write_csv)
from .rng import Rng
from .stats import pinball

USAGE = """Fashionably Late – delivery date estimator (Python)
Copyright (c) 2026 Nick Dinges – MIT License

  gen       --n 5000 --seed 42 --out orders.csv
  backtest  --data orders.csv [--samples 2000] [--seed 7]
  predict   --data orders.csv --process SLS --partner P017 --load 0.7
            [--w 14] [--done engineering=2.1,assignment=0.8]
            [--running queue=3] [--cost-late 4 --cost-early 1]
            [--model full|partner|naive] [--n 20000] [--seed 1]
"""

VARIANTS = {"naive": (False, False), "partner": (True, False), "full": (True, True)}


def parse_args(a: list) -> dict:
    out = {}
    for i in range(0, len(a), 2):
        if not a[i].startswith("--") or i + 1 >= len(a):
            raise ValueError(f'expected argument: --name value (at "{a[i]}")')
        out[a[i][2:]] = a[i + 1]
    return out


def num(a: dict, k: str, default: float) -> float:
    if k not in a:
        return default
    try:
        return float(a[k])
    except ValueError:
        raise ValueError(f"--{k} is not a number") from None


def cmd_gen(a: dict) -> None:
    orders = generate(int(num(a, "n", 5000)), int(num(a, "seed", 42)))
    out = a.get("out", "orders.csv")
    write_csv(out, orders)
    print(f"wrote {len(orders)} orders to {out}")


def cmd_backtest(a: dict) -> None:
    orders = read_csv(a.get("data", "orders.csv"))
    test = [o for i, o in enumerate(orders) if i % 5 == 0]
    train = [o for i, o in enumerate(orders) if i % 5 != 0]
    ns = int(num(a, "samples", 2000))
    seed = int(num(a, "seed", 7))
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    print("Backtest: %d training orders, %d test orders, %d samples per forecast\n"
          % (len(train), len(test), ns))

    results = []
    full = None
    for name, (up, uf) in VARIANTS.items():
        m = Model.fit(train, up, uf)
        if name == "full":
            full = m
        rng = Rng(seed)
        r = {"cov": [0.0] * len(levels), "crps": 0.0, "pin80": 0.0, "mean80": 0.0, "mean95": 0.0}
        for o in test:
            d = m.simulate(Query(o.process, o.partner, o.load), ns, rng)
            y = total(o.d)
            for j, q in enumerate(levels):
                if y <= d.quantile(q):
                    r["cov"][j] += 1
            r["crps"] += d.crps(y)
            r["pin80"] += pinball(y, d.quantile(0.8), 0.8)
            r["mean80"] += d.quantile(0.8)
            r["mean95"] += d.quantile(0.95)
        nt = len(test)
        r["cov"] = [c / nt for c in r["cov"]]
        for k in ("crps", "pin80", "mean80", "mean95"):
            r[k] /= nt
        results.append(r)

    print("Estimated share of variance explained by the common shock (l²):")
    for s in range(N):
        g, si = full.gamma[s], full.sigma_i[s]
        print("  %-15s %.2f" % (STAGES[s], g * g / (g * g + si * si)))
    print("\nCalibration: share of test orders with actual duration ≤ forecast quantile")
    print("  Target%7s  %8s  %7s" % ("naive", "partner", "full"))
    for j, q in enumerate(levels):
        print("  %3.0f%%  %6.1f%%  %7.1f%%  %6.1f%%" % (q * 100, results[0]["cov"][j] * 100,
                                                     results[1]["cov"][j] * 100, results[2]["cov"][j] * 100))
    print("\n  %-28s %7s  %8s  %7s" % ("Scores (lower is better)", "naive", "partner", "full"))
    for label, k in (("CRPS (days)", "crps"), ("Pinball loss P80 (days)", "pin80"),
                     ("Mean P80 commitment (days)", "mean80"), ("Mean P95 commitment (days)", "mean95")):
        print("  %-28s %7.3f  %8.3f  %7.3f" % (label, results[0][k], results[1][k], results[2][k]))


def parse_stage_map(s: str) -> dict:
    out = {}
    if not s:
        return out
    for kv in s.split(","):
        if "=" not in kv:
            raise ValueError(f'expected stage=days, got "{kv}"')
        k, v = kv.split("=", 1)
        idx = stage_index(k.strip())
        try:
            out[idx] = float(v.strip())
        except ValueError:
            raise ValueError(f'not a number in "{kv}"') from None
    return out


def cmd_predict(a: dict) -> None:
    orders = read_csv(a.get("data", "orders.csv"))
    variant = a.get("model", "full")
    if variant not in VARIANTS:
        raise ValueError("--model must be full, partner or naive")
    process = a.get("process", "SLS").upper()
    if process not in PROCESSES:
        raise ValueError("--process must be one of " + ", ".join(PROCESSES))
    q = Query(process, a.get("partner", ""), num(a, "load", 0.5),
              parse_stage_map(a.get("done", "")), parse_stage_map(a.get("running", "")))
    for s in q.running:
        if s in q.done:
            raise ValueError(f"stage {STAGES[s]} is both done and running")

    up, uf = VARIANTS[variant]
    m = Model.fit(orders, up, uf)
    d = m.simulate(q, int(num(a, "n", 20000)), Rng(int(num(a, "seed", 1))))

    p_label = q.partner
    if up and q.partner not in m.u[QUEUE]:
        p_label += " (unknown → process average)"
    print("Order: %s at %s, load %.2f, model %s" % (q.process, p_label, q.load, variant))
    parts = []
    for s in range(N):
        if s in q.done:
            parts.append("%s done (%g d)" % (STAGES[s], q.done[s]))
        elif s in q.running:
            parts.append("%s running for %g d" % (STAGES[s], q.running[s]))
    print("Progress: %s" % (", ".join(parts) if parts else "not started yet"))
    print("Samples: %d (effective %.0f)" % (len(d.x), d.ess))
    if d.ess < 1000:
        print("Note: few effective samples – this order is an outlier, increase --n")
    print()

    if "w" in a:
        w = num(a, "w", 0)
        print("P(done within %g days) = %.1f %%" % (w, d.cdf(w) * 100))
    print("P50 = %.1f   P80 = %.1f   P90 = %.1f   P95 = %.1f days"
          % (d.quantile(0.5), d.quantile(0.8), d.quantile(0.9), d.quantile(0.95)))
    cl, ce = num(a, "cost-late", 4), num(a, "cost-early", 1)
    qs = commit_quantile(cl, ce)
    print("Commitment (q* = %.2f at cost late %g : early %g): %.1f days\n" % (qs, cl, ce, d.quantile(qs)))

    print("Delivery probability by day:")
    lo, hi = math.floor(d.quantile(0.02)), math.ceil(d.quantile(0.99))
    step = max(1.0, math.ceil((hi - lo) / 12))
    w = float(lo)
    while w <= hi:
        p = d.cdf(w)
        print("  ≤ %3.0f days  %5.1f %%  %s" % (w, p * 100, "█" * int(round_half_away(p * 30))))
        w += step


def round_half_away(x: float) -> float:
    """Rounds .5 away from zero like Go, PHP, Rust and C# (Python's round() rounds to even)."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def main() -> None:
    try:
        cmd = sys.argv[1] if len(sys.argv) > 1 else ""
        args = parse_args(sys.argv[2:])
        if cmd == "gen":
            cmd_gen(args)
        elif cmd == "backtest":
            cmd_backtest(args)
        elif cmd == "predict":
            cmd_predict(args)
        else:
            raise ValueError("no command given" if cmd == "" else f'unknown command "{cmd}"')
    except ValueError as e:
        sys.stderr.write(f"Error: {e}\n{USAGE}")
        sys.exit(1)


if __name__ == "__main__":
    main()
