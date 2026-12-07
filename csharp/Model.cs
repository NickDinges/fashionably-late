// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

using System.Globalization;
using System.Text;

namespace FashionablyLate;

// ---------------------------------------------------------------- process

public static class Process
{
    public static readonly string[] Stages = { "engineering", "assignment", "queue", "manufacturing",
        "postprocessing", "qa", "docs", "shipping" };
    public const int N = 8, Queue = 2, Manuf = 3;
    public static readonly string[] Processes = { "SLS", "MJF", "FDM", "METAL" };

    /// <summary>Stages whose duration depends strongly on the individual manufacturing partner.</summary>
    public static readonly bool[] PartnerStage = { false, false, true, true, false, false, false, false };

    /// <summary>Everything is sequential except QA and documentation/certificates, which run in parallel (→ maximum).</summary>
    public static double Total(double[] d) => d[0] + d[1] + d[2] + d[3] + d[4] + Math.Max(d[5], d[6]) + d[7];

    public static int StageIndex(string name)
    {
        var i = Array.IndexOf(Stages, name);
        if (i < 0) throw new ArgumentException($"unknown stage \"{name}\"");
        return i;
    }
}

// ---------------------------------------------------------------- data

public sealed record Order(string Id, string Process, string Partner, double Load, double[] D);

public static class Data
{
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // --------------------------------------- synthetic ground truth (generator)

    private static readonly Dictionary<string, double[]> TruthMedian = new()
    {
        //                eng assign queue manuf post qa  docs ship
        ["SLS"] = new[] { 2, 1, 3, 2.0, 1.0, 1, 1.5, 3 },
        ["MJF"] = new[] { 2, 1, 3, 1.5, 1.0, 1, 1.5, 3 },
        ["FDM"] = new[] { 2, 1, 3, 1.0, 0.5, 1, 1.5, 3 },
        ["METAL"] = new[] { 2, 1, 3, 5.0, 4.0, 1, 1.5, 3 },
    };
    private static readonly double[] TruthLoadSlope = { 0, 0, 1.5, 0.3, 0, 0, 0, 0 };
    private static readonly double[] TruthSigma = { 0.5, 0.6, 0.5, 0.35, 0.45, 0.4, 0.7, 0.4 };
    private static readonly double[] TruthGamma = { 0.1, 0.1, 0.4, 0.3, 0.25, 0.1, 0.05, 0.3 };
    private const int NPartners = 450;

    private static double Round4(double x) => double.Parse(x.ToString("F4", Inv), Inv);

    public static List<Order> Generate(int n, ulong seed)
    {
        var rng = new Rng(seed);
        var ps = new (string Proc, double Uq, double Um)[NPartners];
        for (var k = 0; k < NPartners; k++)
        {
            var proc = Process.Processes[(int)(rng.Float() * 4)];
            var uq = 0.4 * rng.Normal();
            var um = 0.25 * rng.Normal();
            ps[k] = (proc, uq, um);
        }
        // Long tail: a few partners get many orders, most get only a few.
        var cum = new double[NPartners];
        var acc = 0.0;
        for (var k = 0; k < NPartners; k++)
        {
            acc += 1.0 / Math.Pow(k + 1, 0.8);
            cum[k] = acc;
        }
        var orders = new List<Order>(n);
        for (var i = 0; i < n; i++)
        {
            var u = rng.Float() * acc;
            var k = 0;
            while (cum[k] < u) k++;
            var p = ps[k];
            var load = 0.1 + 0.85 * rng.Float();
            var z = rng.Normal(); // common shock of the order
            var d = new double[Process.N];
            for (var s = 0; s < Process.N; s++)
            {
                var mu = Math.Log(TruthMedian[p.Proc][s]) + TruthLoadSlope[s] * (load - 0.5);
                if (s == Process.Queue) mu += p.Uq;
                else if (s == Process.Manuf) mu += p.Um;
                d[s] = Round4(Math.Exp(mu + TruthGamma[s] * z + TruthSigma[s] * rng.Normal()));
            }
            orders.Add(new Order($"A{i + 1:D5}", p.Proc, $"P{k + 1:D3}", Round4(load), d));
        }
        return orders;
    }

    public static void WriteCsv(string path, List<Order> orders)
    {
        var sb = new StringBuilder();
        sb.Append("order_id,process,partner,load,").Append(string.Join(",", Process.Stages)).Append('\n');
        foreach (var o in orders)
        {
            sb.Append(o.Id).Append(',').Append(o.Process).Append(',').Append(o.Partner).Append(',')
              .Append(o.Load.ToString("F4", Inv));
            foreach (var v in o.D) sb.Append(',').Append(v.ToString("F4", Inv));
            sb.Append('\n');
        }
        try { File.WriteAllText(path, sb.ToString()); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        { throw new ArgumentException($"cannot write {path}: {e.Message}"); }
    }

    public static List<Order> ReadCsv(string path)
    {
        string[] lines;
        try { lines = File.ReadAllLines(path); }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        { throw new ArgumentException($"cannot read {path}: {e.Message}"); }
        var outList = new List<Order>();
        for (var ln = 1; ln < lines.Length; ln++)
        {
            if (string.IsNullOrWhiteSpace(lines[ln])) continue;
            var r = lines[ln].Split(',');
            if (r.Length < 4 + Process.N) throw new ArgumentException($"line {ln + 1}: too few columns");
            double Num(string s) => double.TryParse(s.Trim(), NumberStyles.Float, Inv, out var v)
                ? v : throw new ArgumentException($"line {ln + 1}: not a number \"{s}\"");
            var d = new double[Process.N];
            for (var s = 0; s < Process.N; s++) d[s] = Num(r[4 + s]);
            outList.Add(new Order(r[0], r[1], r[2], Num(r[3]), d));
        }
        return outList;
    }
}

// ---------------------------------------------------------------- model
//
// log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε
//   z ~ N(0,1) shared by all stages of an order, ε ~ N(0,1) per stage.

public sealed record Query(string Process, string Partner, double Load,
    Dictionary<int, double> Done,      // completed stages: actual duration
    Dictionary<int, double> Running);  // running stages: days elapsed so far

public sealed class Model
{
    public readonly bool UsePartner, UseFactor;
    public readonly Dictionary<string, double>[] A = new Dictionary<string, double>[Process.N];
    public readonly double[] B = new double[Process.N];
    public readonly Dictionary<string, double>[] U = new Dictionary<string, double>[Process.N];
    public readonly double[] Gamma = new double[Process.N];  // loading on the common shock
    public readonly double[] SigmaI = new double[Process.N]; // idiosyncratic spread

    private Model(bool usePartner, bool useFactor)
    {
        UsePartner = usePartner;
        UseFactor = useFactor;
        for (var s = 0; s < Process.N; s++)
        {
            A[s] = new Dictionary<string, double>();
            U[s] = new Dictionary<string, double>();
        }
    }

    public double Mu(int s, string process, string partner, double load) =>
        A[s].GetValueOrDefault(process) + B[s] * load + U[s].GetValueOrDefault(partner);

    public static Model Fit(List<Order> orders, bool usePartner, bool useFactor)
    {
        var m = new Model(usePartner, useFactor);
        var n = orders.Count;
        var res = new double[n][];
        for (var i = 0; i < n; i++) res[i] = new double[Process.N];

        for (var s = 0; s < Process.N; s++)
        {
            // 1) baseline per process + shared load slope (within OLS)
            var y = new double[n];
            var sumL = new Dictionary<string, double>();
            var sumY = new Dictionary<string, double>();
            var cnt = new Dictionary<string, double>();
            for (var i = 0; i < n; i++)
            {
                var o = orders[i];
                y[i] = Math.Log(Math.Max(o.D[s], 1e-4));
                sumL[o.Process] = sumL.GetValueOrDefault(o.Process) + o.Load;
                sumY[o.Process] = sumY.GetValueOrDefault(o.Process) + y[i];
                cnt[o.Process] = cnt.GetValueOrDefault(o.Process) + 1;
            }
            double sxy = 0, sxx = 0;
            for (var i = 0; i < n; i++)
            {
                var p = orders[i].Process;
                var dl = orders[i].Load - sumL[p] / cnt[p];
                sxy += dl * (y[i] - sumY[p] / cnt[p]);
                sxx += dl * dl;
            }
            m.B[s] = sxx > 0 ? sxy / sxx : 0.0;
            foreach (var (p, c) in cnt) m.A[s][p] = (sumY[p] - m.B[s] * sumL[p]) / c;
            for (var i = 0; i < n; i++)
                res[i][s] = y[i] - m.A[s][orders[i].Process] - m.B[s] * orders[i].Load;

            // 2) partner effects with shrinkage (empirical Bayes, partial pooling)
            if (usePartner && Process.PartnerStage[s])
            {
                var sum = new Dictionary<string, double>();
                var nk = new Dictionary<string, double>();
                for (var i = 0; i < n; i++)
                {
                    var p = orders[i].Partner;
                    sum[p] = sum.GetValueOrDefault(p) + res[i][s];
                    nk[p] = nk.GetValueOrDefault(p) + 1;
                }
                var ssw = 0.0;
                for (var i = 0; i < n; i++)
                {
                    var p = orders[i].Partner;
                    var d = res[i][s] - sum[p] / nk[p];
                    ssw += d * d;
                }
                double k = nk.Count;
                var sigW2 = ssw / Math.Max(n - k, 1.0);
                double mm2 = 0, inv = 0;
                foreach (var (p, c) in nk)
                {
                    var mk = sum[p] / c;
                    mm2 += mk * mk;
                    inv += 1.0 / c;
                }
                var tau2 = Math.Max(mm2 / k - sigW2 * inv / k, 1e-6);
                foreach (var (p, c) in nk) m.U[s][p] = sum[p] / c * tau2 / (tau2 + sigW2 / c);
                for (var i = 0; i < n; i++) res[i][s] -= m.U[s][orders[i].Partner];
            }
        }

        // 3) spread per stage and one-factor model for the correlation
        var sd = new double[Process.N];
        for (var s = 0; s < Process.N; s++)
        {
            var q = 0.0;
            foreach (var r in res) q += r[s] * r[s];
            sd[s] = Math.Sqrt(q / n);
        }
        var corr = new double[Process.N, Process.N];
        for (var s = 0; s < Process.N; s++)
            for (var t = 0; t < Process.N; t++)
            {
                var c = 0.0;
                foreach (var r in res) c += r[s] * r[t];
                corr[s, t] = c / n / (sd[s] * sd[t]);
            }
        for (var s = 0; s < Process.N; s++)
        {
            var l2 = 0.0;
            if (useFactor)
            {
                // Spearman: c_st = l_s·l_t ⇒ l_s² = Σ_{t≠u} c_st·c_su / Σ_{t≠u} c_tu (t,u ≠ s)
                double rowSum = 0, rowSq = 0, den = 0;
                for (var t = 0; t < Process.N; t++)
                {
                    if (t == s) continue;
                    rowSum += corr[s, t];
                    rowSq += corr[s, t] * corr[s, t];
                    for (var u = 0; u < Process.N; u++)
                        if (u != s && u != t) den += corr[t, u];
                }
                if (den > 0) l2 = Math.Min(Math.Max((rowSum * rowSum - rowSq) / den, 0.0), 0.95);
            }
            m.Gamma[s] = Math.Sqrt(l2) * sd[s];
            m.SigmaI[s] = Math.Sqrt(1.0 - l2) * sd[s];
        }
        return m;
    }

    /// <summary>
    /// Draws n total lead times from order start. Completed stages shift the posterior
    /// of the common shock; running stages are drawn truncated and weighted by
    /// likelihood weighting.
    /// </summary>
    public Dist Simulate(Query q, int n, Rng rng)
    {
        var mu = new double[Process.N];
        for (var s = 0; s < Process.N; s++) mu[s] = Mu(s, q.Process, q.Partner, q.Load);
        double prec = 1.0, num = 0.0;
        for (var s = 0; s < Process.N; s++)
        {
            if (q.Done.TryGetValue(s, out var dd) && SigmaI[s] > 0)
            {
                var r = Math.Log(Math.Max(dd, 1e-4)) - mu[s];
                var v = SigmaI[s] * SigmaI[s];
                prec += Gamma[s] * Gamma[s] / v;
                num += Gamma[s] * r / v;
            }
        }
        double zMean = num / prec, zSd = 1.0 / Math.Sqrt(prec);

        var x = new double[n];
        var w = new double[n];
        var d = new double[Process.N];
        for (var i = 0; i < n; i++)
        {
            var z = zMean + zSd * rng.Normal();
            var wt = 1.0;
            for (var s = 0; s < Process.N; s++)
            {
                var loc = mu[s] + Gamma[s] * z;
                if (q.Done.TryGetValue(s, out var done)) d[s] = done;
                else if (q.Running.TryGetValue(s, out var t))
                {
                    var a = (Math.Log(Math.Max(t, 1e-4)) - loc) / SigmaI[s];
                    wt *= Stats.NormTail(a);
                    d[s] = Math.Max(Math.Exp(loc + SigmaI[s] * Stats.TruncNormalAbove(a, rng)), t);
                }
                else d[s] = Math.Exp(loc + SigmaI[s] * rng.Normal());
            }
            x[i] = Process.Total(d);
            w[i] = wt;
        }
        return new Dist(x, w);
    }

    /// <summary>Newsvendor quantile q* = c_late / (c_late + c_early).</summary>
    public static double CommitQuantile(double costLate, double costEarly) => costLate / (costLate + costEarly);
}
