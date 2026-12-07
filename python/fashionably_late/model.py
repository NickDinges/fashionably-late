# Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.
#
# Note: plain for-loops are used for every sum on purpose. Python's built-in
# sum() uses compensated summation since 3.12, which would make results differ
# in the last bits from the other implementations.

import math
from dataclasses import dataclass, field

from .rng import Rng
from .stats import Dist, norm_tail, trunc_normal_above

# ---------------------------------------------------------------- process

STAGES = ["engineering", "assignment", "queue", "manufacturing",
          "postprocessing", "qa", "docs", "shipping"]
N = 8
QUEUE, MANUF = 2, 3
PROCESSES = ["SLS", "MJF", "FDM", "METAL"]
# Stages whose duration depends strongly on the individual manufacturing partner.
PARTNER_STAGE = [False, False, True, True, False, False, False, False]


def total(d) -> float:
    """Everything is sequential except QA and documentation/certificates,
    which run in parallel (→ maximum)."""
    return d[0] + d[1] + d[2] + d[3] + d[4] + max(d[5], d[6]) + d[7]


def stage_index(name: str) -> int:
    try:
        return STAGES.index(name)
    except ValueError:
        raise ValueError(f'unknown stage "{name}"') from None


# ---------------------------------------------------------------- data

@dataclass
class Order:
    id: str
    process: str
    partner: str
    load: float
    d: list


# ------------------------------------------- synthetic ground truth (generator)

TRUTH_MEDIAN = {
    #         eng assign queue manuf post qa  docs ship
    "SLS":   [2, 1, 3, 2.0, 1.0, 1, 1.5, 3],
    "MJF":   [2, 1, 3, 1.5, 1.0, 1, 1.5, 3],
    "FDM":   [2, 1, 3, 1.0, 0.5, 1, 1.5, 3],
    "METAL": [2, 1, 3, 5.0, 4.0, 1, 1.5, 3],
}
TRUTH_LOAD_SLOPE = [0, 0, 1.5, 0.3, 0, 0, 0, 0]
TRUTH_SIGMA = [0.5, 0.6, 0.5, 0.35, 0.45, 0.4, 0.7, 0.4]
TRUTH_GAMMA = [0.1, 0.1, 0.4, 0.3, 0.25, 0.1, 0.05, 0.3]
N_PARTNERS = 450


def _round4(x: float) -> float:
    return float("%.4f" % x)


def generate(n: int, seed: int) -> list:
    rng = Rng(seed)
    ps = []
    for _ in range(N_PARTNERS):
        proc = PROCESSES[int(rng.float() * 4)]
        uq = 0.4 * rng.normal()
        um = 0.25 * rng.normal()
        ps.append((proc, uq, um))
    # Long tail: a few partners get many orders, most get only a few.
    cum = []
    acc = 0.0
    for k in range(N_PARTNERS):
        acc += 1.0 / ((k + 1) ** 0.8)
        cum.append(acc)
    orders = []
    for i in range(n):
        u = rng.float() * acc
        k = 0
        while cum[k] < u:
            k += 1
        proc, uq, um = ps[k]
        load = 0.1 + 0.85 * rng.float()
        z = rng.normal()  # common shock of the order
        d = []
        for s in range(N):
            mu = math.log(TRUTH_MEDIAN[proc][s]) + TRUTH_LOAD_SLOPE[s] * (load - 0.5)
            if s == QUEUE:
                mu += uq
            elif s == MANUF:
                mu += um
            d.append(_round4(math.exp(mu + TRUTH_GAMMA[s] * z + TRUTH_SIGMA[s] * rng.normal())))
        orders.append(Order("A%05d" % (i + 1), proc, "P%03d" % (k + 1), _round4(load), d))
    return orders


def write_csv(path: str, orders: list) -> None:
    with open(path, "w", newline="") as f:
        f.write(",".join(["order_id", "process", "partner", "load"] + STAGES) + "\n")
        for o in orders:
            row = [o.id, o.process, o.partner, "%.4f" % o.load] + ["%.4f" % v for v in o.d]
            f.write(",".join(row) + "\n")


def read_csv(path: str) -> list:
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e.strerror}") from None
    out = []
    for ln, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        r = line.split(",")
        if len(r) < 4 + N:
            raise ValueError(f"line {ln}: too few columns")
        try:
            out.append(Order(r[0], r[1], r[2], float(r[3]), [float(v) for v in r[4:4 + N]]))
        except ValueError:
            raise ValueError(f"line {ln}: not a number") from None
    return out


# ---------------------------------------------------------------- model
#
# log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε
#   z ~ N(0,1) shared by all stages of an order, ε ~ N(0,1) per stage.

class Model:
    def __init__(self, use_partner: bool, use_factor: bool):
        self.use_partner = use_partner
        self.use_factor = use_factor
        self.a = [dict() for _ in range(N)]
        self.b = [0.0] * N
        self.u = [dict() for _ in range(N)]
        self.gamma = [0.0] * N    # loading on the common shock
        self.sigma_i = [0.0] * N  # idiosyncratic spread

    def mu(self, s: int, process: str, partner: str, load: float) -> float:
        return self.a[s].get(process, 0.0) + self.b[s] * load + self.u[s].get(partner, 0.0)

    @classmethod
    def fit(cls, orders: list, use_partner: bool, use_factor: bool) -> "Model":
        m = cls(use_partner, use_factor)
        n = len(orders)
        res = [[0.0] * N for _ in range(n)]

        for s in range(N):
            # 1) baseline per process + shared load slope (within OLS)
            y = [math.log(max(o.d[s], 1e-4)) for o in orders]
            sum_l, sum_y, cnt = {}, {}, {}
            for i, o in enumerate(orders):
                p = o.process
                sum_l[p] = sum_l.get(p, 0.0) + o.load
                sum_y[p] = sum_y.get(p, 0.0) + y[i]
                cnt[p] = cnt.get(p, 0) + 1
            sxy = sxx = 0.0
            for i, o in enumerate(orders):
                p = o.process
                dl = o.load - sum_l[p] / cnt[p]
                sxy += dl * (y[i] - sum_y[p] / cnt[p])
                sxx += dl * dl
            m.b[s] = sxy / sxx if sxx > 0 else 0.0
            for p, c in cnt.items():
                m.a[s][p] = (sum_y[p] - m.b[s] * sum_l[p]) / c
            for i, o in enumerate(orders):
                res[i][s] = y[i] - m.a[s][o.process] - m.b[s] * o.load

            # 2) partner effects with shrinkage (empirical Bayes, partial pooling)
            if use_partner and PARTNER_STAGE[s]:
                psum, nk = {}, {}
                for i, o in enumerate(orders):
                    psum[o.partner] = psum.get(o.partner, 0.0) + res[i][s]
                    nk[o.partner] = nk.get(o.partner, 0) + 1
                ssw = 0.0
                for i, o in enumerate(orders):
                    d = res[i][s] - psum[o.partner] / nk[o.partner]
                    ssw += d * d
                k = float(len(nk))
                sig_w2 = ssw / max(n - k, 1.0)
                mm2 = inv = 0.0
                for p, c in nk.items():
                    mk = psum[p] / c
                    mm2 += mk * mk
                    inv += 1.0 / c
                tau2 = max(mm2 / k - sig_w2 * inv / k, 1e-6)
                for p, c in nk.items():
                    m.u[s][p] = (psum[p] / c) * tau2 / (tau2 + sig_w2 / c)
                for i, o in enumerate(orders):
                    res[i][s] -= m.u[s][o.partner]

        # 3) spread per stage and one-factor model for the correlation
        sd = [0.0] * N
        for s in range(N):
            q = 0.0
            for r in res:
                q += r[s] * r[s]
            sd[s] = math.sqrt(q / n)
        corr = [[0.0] * N for _ in range(N)]
        for s in range(N):
            for t in range(N):
                c = 0.0
                for r in res:
                    c += r[s] * r[t]
                corr[s][t] = c / n / (sd[s] * sd[t])
        for s in range(N):
            l2 = 0.0
            if use_factor:
                # Spearman: c_st = l_s·l_t ⇒ l_s² = Σ_{t≠u} c_st·c_su / Σ_{t≠u} c_tu (t,u ≠ s)
                row_sum = row_sq = den = 0.0
                for t in range(N):
                    if t == s:
                        continue
                    row_sum += corr[s][t]
                    row_sq += corr[s][t] * corr[s][t]
                    for u in range(N):
                        if u != s and u != t:
                            den += corr[t][u]
                if den > 0:
                    l2 = min(max((row_sum * row_sum - row_sq) / den, 0.0), 0.95)
            m.gamma[s] = math.sqrt(l2) * sd[s]
            m.sigma_i[s] = math.sqrt(1.0 - l2) * sd[s]
        return m

    def simulate(self, q: "Query", n: int, rng: Rng) -> Dist:
        """Draws n total lead times from order start. Completed stages shift the
        posterior of the common shock; running stages are drawn truncated and
        weighted by likelihood weighting."""
        mu = [self.mu(s, q.process, q.partner, q.load) for s in range(N)]
        prec, num = 1.0, 0.0
        for s in range(N):
            if s in q.done and self.sigma_i[s] > 0:
                r = math.log(max(q.done[s], 1e-4)) - mu[s]
                v = self.sigma_i[s] * self.sigma_i[s]
                prec += self.gamma[s] * self.gamma[s] / v
                num += self.gamma[s] * r / v
        z_mean, z_sd = num / prec, 1.0 / math.sqrt(prec)

        gamma, sig = self.gamma, self.sigma_i
        done, running = q.done, q.running
        x, w = [], []
        for _ in range(n):
            z = z_mean + z_sd * rng.normal()
            wt = 1.0
            d = [0.0] * N
            for s in range(N):
                loc = mu[s] + gamma[s] * z
                if s in done:
                    d[s] = done[s]
                elif s in running:
                    t = running[s]
                    a = (math.log(max(t, 1e-4)) - loc) / sig[s]
                    wt *= norm_tail(a)
                    d[s] = max(math.exp(loc + sig[s] * trunc_normal_above(a, rng)), t)
                else:
                    d[s] = math.exp(loc + sig[s] * rng.normal())
            x.append(total(d))
            w.append(wt)
        return Dist(x, w)


@dataclass
class Query:
    process: str
    partner: str
    load: float
    done: dict = field(default_factory=dict)     # completed stages: actual duration
    running: dict = field(default_factory=dict)  # running stages: days elapsed so far


def commit_quantile(cost_late: float, cost_early: float) -> float:
    """Newsvendor quantile q* = c_late / (c_late + c_early)."""
    return cost_late / (cost_late + cost_early)
