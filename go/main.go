// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

package main

import (
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

const usage = `Fashionably Late – delivery date estimator (Go)
Copyright (c) 2026 Nick Dinges – MIT License

  gen       --n 5000 --seed 42 --out orders.csv
  backtest  --data orders.csv [--samples 2000] [--seed 7]
  predict   --data orders.csv --process SLS --partner P017 --load 0.7
            [--w 14] [--done engineering=2.1,assignment=0.8]
            [--running queue=3] [--cost-late 4 --cost-early 1]
            [--model full|partner|naive] [--n 20000] [--seed 1]
`

func main() {
	if len(os.Args) < 2 {
		fmt.Print(usage)
		os.Exit(1)
	}
	args, err := parseArgs(os.Args[2:])
	if err == nil {
		switch os.Args[1] {
		case "gen":
			err = cmdGen(args)
		case "backtest":
			err = cmdBacktest(args)
		case "predict":
			err = cmdPredict(args)
		default:
			err = fmt.Errorf("unknown command %q", os.Args[1])
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "Error:", err)
		fmt.Fprint(os.Stderr, usage)
		os.Exit(1)
	}
}

type Args map[string]string

func parseArgs(a []string) (Args, error) {
	out := Args{}
	for i := 0; i < len(a); i += 2 {
		if !strings.HasPrefix(a[i], "--") || i+1 >= len(a) {
			return nil, fmt.Errorf("expected argument: --name value (at %q)", a[i])
		}
		out[a[i][2:]] = a[i+1]
	}
	return out, nil
}

func (a Args) Str(k, def string) string {
	if v, ok := a[k]; ok {
		return v
	}
	return def
}

func (a Args) Float(k string, def float64) float64 {
	if v, ok := a[k]; ok {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: --%s is not a number\n", k)
			os.Exit(1)
		}
		return f
	}
	return def
}

func variants() []struct {
	Name string
	Opt  Options
} {
	return []struct {
		Name string
		Opt  Options
	}{
		{"naive", Options{false, false}},
		{"partner", Options{true, false}},
		{"full", Options{true, true}},
	}
}

func cmdGen(a Args) error {
	orders := Generate(int(a.Float("n", 5000)), uint64(a.Float("seed", 42)))
	out := a.Str("out", "orders.csv")
	f, err := os.Create(out)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := WriteCSV(f, orders); err != nil {
		return err
	}
	fmt.Printf("wrote %d orders to %s\n", len(orders), out)
	return nil
}

func cmdBacktest(a Args) error {
	orders, err := ReadCSV(a.Str("data", "orders.csv"))
	if err != nil {
		return err
	}
	var train, test []Order
	for i, o := range orders {
		if i%5 == 0 {
			test = append(test, o)
		} else {
			train = append(train, o)
		}
	}
	ns := int(a.Float("samples", 2000))
	seed := uint64(a.Float("seed", 7))
	levels := []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}

	fmt.Printf("Backtest: %d training orders, %d test orders, %d samples per forecast\n\n",
		len(train), len(test), ns)

	type result struct {
		cov                         []float64
		crps, pin80, mean80, mean95 float64
	}
	var results []result
	var full *Model
	for _, v := range variants() {
		m := Fit(train, v.Opt)
		if v.Name == "full" {
			full = m
		}
		rng := NewRNG(seed)
		r := result{cov: make([]float64, len(levels))}
		for _, o := range test {
			d := m.Simulate(Query{Process: o.Process, Partner: o.Partner, Load: o.Load}, ns, rng)
			y := Total(&o.D)
			for j, q := range levels {
				if y <= d.Quantile(q) {
					r.cov[j]++
				}
			}
			r.crps += d.CRPS(y)
			r.pin80 += Pinball(y, d.Quantile(0.8), 0.8)
			r.mean80 += d.Quantile(0.8)
			r.mean95 += d.Quantile(0.95)
		}
		nt := float64(len(test))
		for j := range r.cov {
			r.cov[j] /= nt
		}
		r.crps /= nt
		r.pin80 /= nt
		r.mean80 /= nt
		r.mean95 /= nt
		results = append(results, r)
	}

	fmt.Println("Estimated share of variance explained by the common shock (l²):")
	for s := 0; s < nStages; s++ {
		g, si := full.Gamma[s], full.SigmaI[s]
		fmt.Printf("  %-15s %.2f\n", Stages[s], g*g/(g*g+si*si))
	}
	fmt.Println()
	fmt.Println("Calibration: share of test orders with actual duration ≤ forecast quantile")
	fmt.Printf("  Target%7s  %8s  %7s\n", "naive", "partner", "full")
	for j, q := range levels {
		fmt.Printf("  %3.0f%%  %6.1f%%  %7.1f%%  %6.1f%%\n", q*100,
			results[0].cov[j]*100, results[1].cov[j]*100, results[2].cov[j]*100)
	}
	fmt.Println()
	fmt.Printf("  %-28s %7s  %8s  %7s\n", "Scores (lower is better)", "naive", "partner", "full")
	row := func(label string, f func(result) float64) {
		fmt.Printf("  %-28s %7.3f  %8.3f  %7.3f\n", label, f(results[0]), f(results[1]), f(results[2]))
	}
	row("CRPS (days)", func(r result) float64 { return r.crps })
	row("Pinball loss P80 (days)", func(r result) float64 { return r.pin80 })
	row("Mean P80 commitment (days)", func(r result) float64 { return r.mean80 })
	row("Mean P95 commitment (days)", func(r result) float64 { return r.mean95 })
	return nil
}

func parseStageMap(s string) (map[int]float64, error) {
	out := map[int]float64{}
	if s == "" {
		return out, nil
	}
	for _, kv := range strings.Split(s, ",") {
		parts := strings.SplitN(kv, "=", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("expected stage=days, got %q", kv)
		}
		idx, err := StageIndex(strings.TrimSpace(parts[0]))
		if err != nil {
			return nil, err
		}
		v, err := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
		if err != nil {
			return nil, fmt.Errorf("not a number in %q", kv)
		}
		out[idx] = v
	}
	return out, nil
}

func cmdPredict(a Args) error {
	orders, err := ReadCSV(a.Str("data", "orders.csv"))
	if err != nil {
		return err
	}
	var opt Options
	found := false
	for _, v := range variants() {
		if v.Name == a.Str("model", "full") {
			opt, found = v.Opt, true
		}
	}
	if !found {
		return fmt.Errorf("--model must be full, partner or naive")
	}
	q := Query{Process: strings.ToUpper(a.Str("process", "SLS")), Partner: a.Str("partner", ""),
		Load: a.Float("load", 0.5)}
	okProc := false
	for _, p := range Processes {
		okProc = okProc || p == q.Process
	}
	if !okProc {
		return fmt.Errorf("--process must be one of %s", strings.Join(Processes, ", "))
	}
	if q.Done, err = parseStageMap(a.Str("done", "")); err != nil {
		return err
	}
	if q.Running, err = parseStageMap(a.Str("running", "")); err != nil {
		return err
	}
	for s := range q.Running {
		if _, dup := q.Done[s]; dup {
			return fmt.Errorf("stage %s is both done and running", Stages[s])
		}
	}

	m := Fit(orders, opt)
	d := m.Simulate(q, int(a.Float("n", 20000)), NewRNG(uint64(a.Float("seed", 1))))

	partner := q.Partner
	if _, known := m.U[sQueue][partner]; !known && opt.Partner {
		partner += " (unknown → process average)"
	}
	fmt.Printf("Order: %s at %s, load %.2f, model %s\n", q.Process, partner, q.Load, a.Str("model", "full"))
	fmt.Printf("Progress: %s\n", describeProgress(q))
	fmt.Printf("Samples: %d (effective %.0f)\n", len(d.X), d.ESS)
	if d.ESS < 1000 {
		fmt.Println("Note: few effective samples – this order is an outlier, increase --n")
	}
	fmt.Println()

	if _, ok := a["w"]; ok {
		w := a.Float("w", 0)
		fmt.Printf("P(done within %g days) = %.1f %%\n", w, d.CDF(w)*100)
	}
	fmt.Printf("P50 = %.1f   P80 = %.1f   P90 = %.1f   P95 = %.1f days\n",
		d.Quantile(0.5), d.Quantile(0.8), d.Quantile(0.9), d.Quantile(0.95))
	cl, ce := a.Float("cost-late", 4), a.Float("cost-early", 1)
	qs := CommitQuantile(cl, ce)
	fmt.Printf("Commitment (q* = %.2f at cost late %g : early %g): %.1f days\n\n", qs, cl, ce, d.Quantile(qs))

	fmt.Println("Delivery probability by day:")
	lo, hi := math.Floor(d.Quantile(0.02)), math.Ceil(d.Quantile(0.99))
	step := math.Max(1, math.Ceil((hi-lo)/12))
	for w := lo; w <= hi; w += step {
		p := d.CDF(w)
		fmt.Printf("  ≤ %3.0f days  %5.1f %%  %s\n", w, p*100, strings.Repeat("█", int(math.Round(p*30))))
	}
	return nil
}

func describeProgress(q Query) string {
	var parts []string
	for s := 0; s < nStages; s++ {
		if v, ok := q.Done[s]; ok {
			parts = append(parts, fmt.Sprintf("%s done (%g d)", Stages[s], v))
		} else if v, ok := q.Running[s]; ok {
			parts = append(parts, fmt.Sprintf("%s running for %g d", Stages[s], v))
		}
	}
	if len(parts) == 0 {
		return "not started yet"
	}
	return strings.Join(parts, ", ")
}
