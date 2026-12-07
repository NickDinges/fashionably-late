// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

using System.Globalization;
using FashionablyLate;

const string usage = """
Fashionably Late – delivery date estimator (C#)
Copyright (c) 2026 Nick Dinges – MIT License

  gen       --n 5000 --seed 42 --out orders.csv
  backtest  --data orders.csv [--samples 2000] [--seed 7]
  predict   --data orders.csv --process SLS --partner P017 --load 0.7
            [--w 14] [--done engineering=2.1,assignment=0.8]
            [--running queue=3] [--cost-late 4 --cost-early 1]
            [--model full|partner|naive] [--n 20000] [--seed 1]

""";

var inv = CultureInfo.InvariantCulture;
var variants = new (string Name, bool Partner, bool Factor)[]
{
    ("naive", false, false), ("partner", true, false), ("full", true, true),
};

string F(double v, int decimals, int width = 0) => v.ToString("F" + decimals, inv).PadLeft(width);
string G(double v) => v.ToString(inv);

try
{
    var cmd = args.Length > 0 ? args[0] : "";
    var a = ParseArgs(args.Skip(1).ToArray());
    switch (cmd)
    {
        case "gen": Gen(a); break;
        case "backtest": Backtest(a); break;
        case "predict": Predict(a); break;
        default: throw new ArgumentException(cmd == "" ? "no command given" : $"unknown command \"{cmd}\"");
    }
    return 0;
}
catch (ArgumentException e)
{
    Console.Error.Write($"Error: {e.Message}\n{usage}");
    return 1;
}

Dictionary<string, string> ParseArgs(string[] a)
{
    var outMap = new Dictionary<string, string>();
    for (var i = 0; i < a.Length; i += 2)
    {
        if (!a[i].StartsWith("--") || i + 1 >= a.Length)
            throw new ArgumentException($"expected argument: --name value (at \"{a[i]}\")");
        outMap[a[i][2..]] = a[i + 1];
    }
    return outMap;
}

double Num(Dictionary<string, string> a, string k, double def)
{
    if (!a.TryGetValue(k, out var v)) return def;
    return double.TryParse(v, NumberStyles.Float, inv, out var d) ? d : throw new ArgumentException($"--{k} is not a number");
}

void Gen(Dictionary<string, string> a)
{
    var orders = Data.Generate((int)Num(a, "n", 5000), (ulong)Num(a, "seed", 42));
    var outPath = a.GetValueOrDefault("out", "orders.csv");
    Data.WriteCsv(outPath, orders);
    Console.WriteLine($"wrote {orders.Count} orders to {outPath}");
}

void Backtest(Dictionary<string, string> a)
{
    var orders = Data.ReadCsv(a.GetValueOrDefault("data", "orders.csv"));
    var test = orders.Where((_, i) => i % 5 == 0).ToList();
    var train = orders.Where((_, i) => i % 5 != 0).ToList();
    var ns = (int)Num(a, "samples", 2000);
    var seed = (ulong)Num(a, "seed", 7);
    double[] levels = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95 };
    Console.WriteLine($"Backtest: {train.Count} training orders, {test.Count} test orders, {ns} samples per forecast\n");

    var cov = new double[3][];
    var scores = new double[3, 4]; // crps, pinball P80, mean P80, mean P95
    Model? full = null;
    for (var v = 0; v < 3; v++)
    {
        var m = Model.Fit(train, variants[v].Partner, variants[v].Factor);
        if (variants[v].Name == "full") full = m;
        var rng = new Rng(seed);
        cov[v] = new double[levels.Length];
        foreach (var o in test)
        {
            var d = m.Simulate(new Query(o.Process, o.Partner, o.Load, new(), new()), ns, rng);
            var y = Process.Total(o.D);
            for (var j = 0; j < levels.Length; j++)
                if (y <= d.Quantile(levels[j])) cov[v][j]++;
            scores[v, 0] += d.Crps(y);
            scores[v, 1] += Stats.Pinball(y, d.Quantile(0.8), 0.8);
            scores[v, 2] += d.Quantile(0.8);
            scores[v, 3] += d.Quantile(0.95);
        }
        for (var j = 0; j < levels.Length; j++) cov[v][j] /= test.Count;
        for (var k = 0; k < 4; k++) scores[v, k] /= test.Count;
    }

    Console.WriteLine("Estimated share of variance explained by the common shock (l²):");
    for (var s = 0; s < Process.N; s++)
    {
        double g = full!.Gamma[s], si = full.SigmaI[s];
        Console.WriteLine($"  {Process.Stages[s],-15} {F(g * g / (g * g + si * si), 2)}");
    }
    Console.WriteLine("\nCalibration: share of test orders with actual duration ≤ forecast quantile");
    Console.WriteLine($"  Target{"naive",7}  {"partner",8}  {"full",7}");
    for (var j = 0; j < levels.Length; j++)
        Console.WriteLine($"  {F(levels[j] * 100, 0, 3)}%  {F(cov[0][j] * 100, 1, 6)}%  {F(cov[1][j] * 100, 1, 7)}%  {F(cov[2][j] * 100, 1, 6)}%");
    Console.WriteLine($"\n  {"Scores (lower is better)",-28} {"naive",7}  {"partner",8}  {"full",7}");
    string[] labels = { "CRPS (days)", "Pinball loss P80 (days)", "Mean P80 commitment (days)", "Mean P95 commitment (days)" };
    for (var k = 0; k < 4; k++)
        Console.WriteLine($"  {labels[k],-28} {F(scores[0, k], 3, 7)}  {F(scores[1, k], 3, 8)}  {F(scores[2, k], 3, 7)}");
}

Dictionary<int, double> ParseStageMap(string s)
{
    var outMap = new Dictionary<int, double>();
    if (s == "") return outMap;
    foreach (var kv in s.Split(','))
    {
        var parts = kv.Split('=', 2);
        if (parts.Length != 2) throw new ArgumentException($"expected stage=days, got \"{kv}\"");
        var idx = Process.StageIndex(parts[0].Trim());
        outMap[idx] = double.TryParse(parts[1].Trim(), NumberStyles.Float, inv, out var v)
            ? v : throw new ArgumentException($"not a number in \"{kv}\"");
    }
    return outMap;
}

void Predict(Dictionary<string, string> a)
{
    var orders = Data.ReadCsv(a.GetValueOrDefault("data", "orders.csv"));
    var variantName = a.GetValueOrDefault("model", "full");
    var variant = variants.FirstOrDefault(v => v.Name == variantName);
    if (variant.Name is null) throw new ArgumentException("--model must be full, partner or naive");
    var process = a.GetValueOrDefault("process", "SLS").ToUpperInvariant();
    if (!Process.Processes.Contains(process))
        throw new ArgumentException("--process must be one of " + string.Join(", ", Process.Processes));
    var q = new Query(process, a.GetValueOrDefault("partner", ""), Num(a, "load", 0.5),
        ParseStageMap(a.GetValueOrDefault("done", "")), ParseStageMap(a.GetValueOrDefault("running", "")));
    foreach (var s in q.Running.Keys)
        if (q.Done.ContainsKey(s)) throw new ArgumentException($"stage {Process.Stages[s]} is both done and running");

    var m = Model.Fit(orders, variant.Partner, variant.Factor);
    var d = m.Simulate(q, (int)Num(a, "n", 20000), new Rng((ulong)Num(a, "seed", 1)));

    var pLabel = q.Partner;
    if (variant.Partner && !m.U[Process.Queue].ContainsKey(q.Partner)) pLabel += " (unknown → process average)";
    Console.WriteLine($"Order: {q.Process} at {pLabel}, load {F(q.Load, 2)}, model {variant.Name}");
    var parts = new List<string>();
    for (var s = 0; s < Process.N; s++)
    {
        if (q.Done.TryGetValue(s, out var v)) parts.Add($"{Process.Stages[s]} done ({G(v)} d)");
        else if (q.Running.TryGetValue(s, out var r)) parts.Add($"{Process.Stages[s]} running for {G(r)} d");
    }
    Console.WriteLine($"Progress: {(parts.Count == 0 ? "not started yet" : string.Join(", ", parts))}");
    Console.WriteLine($"Samples: {d.X.Length} (effective {F(d.Ess, 0)})");
    if (d.Ess < 1000) Console.WriteLine("Note: few effective samples – this order is an outlier, increase --n");
    Console.WriteLine();

    if (a.ContainsKey("w"))
    {
        var w = Num(a, "w", 0);
        Console.WriteLine($"P(done within {G(w)} days) = {F(d.Cdf(w) * 100, 1)} %");
    }
    Console.WriteLine($"P50 = {F(d.Quantile(0.5), 1)}   P80 = {F(d.Quantile(0.8), 1)}   P90 = {F(d.Quantile(0.9), 1)}   P95 = {F(d.Quantile(0.95), 1)} days");
    double cl = Num(a, "cost-late", 4), ce = Num(a, "cost-early", 1);
    var qs = Model.CommitQuantile(cl, ce);
    Console.WriteLine($"Commitment (q* = {F(qs, 2)} at cost late {G(cl)} : early {G(ce)}): {F(d.Quantile(qs), 1)} days\n");

    Console.WriteLine("Delivery probability by day:");
    double lo = Math.Floor(d.Quantile(0.02)), hi = Math.Ceiling(d.Quantile(0.99));
    var step = Math.Max(1, Math.Ceiling((hi - lo) / 12));
    for (var w = lo; w <= hi; w += step)
    {
        var p = d.Cdf(w);
        var bar = new string('█', (int)Math.Round(p * 30, MidpointRounding.AwayFromZero));
        Console.WriteLine($"  ≤ {F(w, 0, 3)} days  {F(p * 100, 1, 5)} %  {bar}");
    }
}
