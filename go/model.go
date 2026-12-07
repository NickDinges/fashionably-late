// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

package main

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
)

// ---------------------------------------------------------------- process

var Stages = []string{"engineering", "assignment", "queue", "manufacturing",
	"postprocessing", "qa", "docs", "shipping"}

const (
	sEng = iota
	sAssign
	sQueue
	sManuf
	sPost
	sQA
	sDocs
	sShip
	nStages
)

var Processes = []string{"SLS", "MJF", "FDM", "METAL"}

// Stages whose duration depends strongly on the individual manufacturing partner.
var partnerStage = [nStages]bool{sQueue: true, sManuf: true}

// Total encodes the process graph: everything is sequential except QA and
// documentation/certificates, which run in parallel (→ maximum).
func Total(d *[nStages]float64) float64 {
	return d[sEng] + d[sAssign] + d[sQueue] + d[sManuf] + d[sPost] +
		math.Max(d[sQA], d[sDocs]) + d[sShip]
}

func StageIndex(name string) (int, error) {
	for i, s := range Stages {
		if s == name {
			return i, nil
		}
	}
	return -1, fmt.Errorf("unknown stage %q", name)
}

// ---------------------------------------------------------------- data

type Order struct {
	ID, Process, Partner string
	Load                 float64
	D                    [nStages]float64
}

// ------------------------------------------------ synthetic ground truth (generator)

var truthMedian = map[string][nStages]float64{
	//        eng assign queue manuf post qa  docs ship
	"SLS":   {2, 1, 3, 2.0, 1.0, 1, 1.5, 3},
	"MJF":   {2, 1, 3, 1.5, 1.0, 1, 1.5, 3},
	"FDM":   {2, 1, 3, 1.0, 0.5, 1, 1.5, 3},
	"METAL": {2, 1, 3, 5.0, 4.0, 1, 1.5, 3},
}
var truthLoadSlope = [nStages]float64{sQueue: 1.5, sManuf: 0.3}
var truthSigma = [nStages]float64{0.5, 0.6, 0.5, 0.35, 0.45, 0.4, 0.7, 0.4}
var truthGamma = [nStages]float64{0.1, 0.1, 0.4, 0.3, 0.25, 0.1, 0.05, 0.3}

const nPartners = 450

func Generate(n int, seed uint64) []Order {
	rng := NewRNG(seed)
	type partner struct {
		proc   string
		uq, um float64
	}
	ps := make([]partner, nPartners)
	for k := range ps {
		ps[k].proc = Processes[int(rng.Float()*4)]
		ps[k].uq = 0.4 * rng.Normal()
		ps[k].um = 0.25 * rng.Normal()
	}
	// Long tail: a few partners get many orders, most get only a few.
	cum := make([]float64, nPartners)
	acc := 0.0
	for k := range cum {
		acc += 1 / math.Pow(float64(k+1), 0.8)
		cum[k] = acc
	}
	orders := make([]Order, n)
	for i := range orders {
		u := rng.Float() * acc
		k := 0
		for cum[k] < u {
			k++
		}
		p := ps[k]
		load := 0.1 + 0.85*rng.Float()
		z := rng.Normal() // common shock of the order
		o := Order{ID: fmt.Sprintf("A%05d", i+1), Process: p.proc,
			Partner: fmt.Sprintf("P%03d", k+1), Load: round4(load)}
		for s := 0; s < nStages; s++ {
			mu := math.Log(truthMedian[p.proc][s]) + truthLoadSlope[s]*(load-0.5)
			if s == sQueue {
				mu += p.uq
			} else if s == sManuf {
				mu += p.um
			}
			o.D[s] = round4(math.Exp(mu + truthGamma[s]*z + truthSigma[s]*rng.Normal()))
		}
		orders[i] = o
	}
	return orders
}

func round4(x float64) float64 {
	v, _ := strconv.ParseFloat(strconv.FormatFloat(x, 'f', 4, 64), 64)
	return v
}

func WriteCSV(w io.Writer, orders []Order) error {
	cw := csv.NewWriter(w)
	cw.Write(append([]string{"order_id", "process", "partner", "load"}, Stages...))
	for _, o := range orders {
		rec := []string{o.ID, o.Process, o.Partner, strconv.FormatFloat(o.Load, 'f', 4, 64)}
		for _, d := range o.D {
			rec = append(rec, strconv.FormatFloat(d, 'f', 4, 64))
		}
		cw.Write(rec)
	}
	cw.Flush()
	return cw.Error()
}

func ReadCSV(path string) ([]Order, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, err
	}
	var out []Order
	for _, r := range rows[1:] {
		o := Order{ID: r[0], Process: r[1], Partner: r[2]}
		o.Load, _ = strconv.ParseFloat(r[3], 64)
		for s := 0; s < nStages; s++ {
			o.D[s], _ = strconv.ParseFloat(r[4+s], 64)
		}
		out = append(out, o)
	}
	return out, nil
}

// ---------------------------------------------------------------- model
//
// log D_s = A[s][process] + B[s]·load + U[s][partner] + Γ[s]·z + Σ[s]·ε
//   z ~ N(0,1) shared by all stages of an order, ε ~ N(0,1) per stage.

type Options struct{ Partner, Factor bool }

type Model struct {
	Opt    Options
	A      [nStages]map[string]float64
	B      [nStages]float64
	U      [nStages]map[string]float64
	Gamma  [nStages]float64 // loading on the common shock
	SigmaI [nStages]float64 // idiosyncratic spread
	Corr   [nStages][nStages]float64
}

func (m *Model) Mu(s int, process, partner string, load float64) float64 {
	return m.A[s][process] + m.B[s]*load + m.U[s][partner]
}

func Fit(orders []Order, opt Options) *Model {
	m := &Model{Opt: opt}
	n := len(orders)
	res := make([][nStages]float64, n)
	for s := 0; s < nStages; s++ {
		// 1) baseline per process + shared load slope (within OLS)
		sumL, sumY, cnt := map[string]float64{}, map[string]float64{}, map[string]float64{}
		y := make([]float64, n)
		for i, o := range orders {
			y[i] = math.Log(math.Max(o.D[s], 1e-4))
			sumL[o.Process] += o.Load
			sumY[o.Process] += y[i]
			cnt[o.Process]++
		}
		var sxy, sxx float64
		for i, o := range orders {
			dl := o.Load - sumL[o.Process]/cnt[o.Process]
			sxy += dl * (y[i] - sumY[o.Process]/cnt[o.Process])
			sxx += dl * dl
		}
		if sxx > 0 {
			m.B[s] = sxy / sxx
		}
		m.A[s] = map[string]float64{}
		for p := range cnt {
			m.A[s][p] = (sumY[p] - m.B[s]*sumL[p]) / cnt[p]
		}
		for i, o := range orders {
			res[i][s] = y[i] - m.A[s][o.Process] - m.B[s]*o.Load
		}

		// 2) partner effects with shrinkage (empirical Bayes, partial pooling)
		m.U[s] = map[string]float64{}
		if opt.Partner && partnerStage[s] {
			sum, nk := map[string]float64{}, map[string]float64{}
			for i, o := range orders {
				sum[o.Partner] += res[i][s]
				nk[o.Partner]++
			}
			var ssw float64
			for i, o := range orders {
				d := res[i][s] - sum[o.Partner]/nk[o.Partner]
				ssw += d * d
			}
			k := float64(len(nk))
			sigW2 := ssw / math.Max(float64(n)-k, 1)
			var mm2, inv float64
			for p := range nk {
				mk := sum[p] / nk[p]
				mm2 += mk * mk
				inv += 1 / nk[p]
			}
			tau2 := math.Max(mm2/k-sigW2*inv/k, 1e-6)
			for p := range nk {
				mk := sum[p] / nk[p]
				m.U[s][p] = mk * tau2 / (tau2 + sigW2/nk[p])
			}
			for i, o := range orders {
				res[i][s] -= m.U[s][o.Partner]
			}
		}
	}

	// 3) spread per stage and one-factor model for the correlation
	var sd [nStages]float64
	for s := 0; s < nStages; s++ {
		var q float64
		for i := range res {
			q += res[i][s] * res[i][s]
		}
		sd[s] = math.Sqrt(q / float64(n))
	}
	for s := 0; s < nStages; s++ {
		for t := 0; t < nStages; t++ {
			var c float64
			for i := range res {
				c += res[i][s] * res[i][t]
			}
			m.Corr[s][t] = c / float64(n) / (sd[s] * sd[t])
		}
	}
	for s := 0; s < nStages; s++ {
		l2 := 0.0
		if opt.Factor {
			// Spearman: c_st = l_s·l_t  ⇒  l_s² = Σ_{t≠u} c_st·c_su / Σ_{t≠u} c_tu  (t,u ≠ s)
			var rowSum, rowSq, den float64
			for t := 0; t < nStages; t++ {
				if t == s {
					continue
				}
				rowSum += m.Corr[s][t]
				rowSq += m.Corr[s][t] * m.Corr[s][t]
				for u := 0; u < nStages; u++ {
					if u != s && u != t {
						den += m.Corr[t][u]
					}
				}
			}
			if den > 0 {
				l2 = math.Min(math.Max((rowSum*rowSum-rowSq)/den, 0), 0.95)
			}
		}
		m.Gamma[s] = math.Sqrt(l2) * sd[s]
		m.SigmaI[s] = math.Sqrt(1-l2) * sd[s]
	}
	return m
}

// ---------------------------------------------------------------- forecast

type Query struct {
	Process, Partner string
	Load             float64
	Done             map[int]float64 // completed stages: actual duration
	Running          map[int]float64 // running stages: days elapsed so far
}

// Simulate draws n total lead times (from order start). Completed stages shift
// the posterior of the common shock z; running stages are drawn truncated and
// weighted by likelihood weighting.
func (m *Model) Simulate(q Query, n int, rng *RNG) *Dist {
	var mu [nStages]float64
	for s := 0; s < nStages; s++ {
		mu[s] = m.Mu(s, q.Process, q.Partner, q.Load)
	}
	prec, num := 1.0, 0.0
	for s := 0; s < nStages; s++ {
		if d, ok := q.Done[s]; ok && m.SigmaI[s] > 0 {
			r := math.Log(math.Max(d, 1e-4)) - mu[s]
			v := m.SigmaI[s] * m.SigmaI[s]
			prec += m.Gamma[s] * m.Gamma[s] / v
			num += m.Gamma[s] * r / v
		}
	}
	zMean, zSD := num/prec, 1/math.Sqrt(prec)

	x := make([]float64, n)
	w := make([]float64, n)
	for i := 0; i < n; i++ {
		z := zMean + zSD*rng.Normal()
		wt := 1.0
		var d [nStages]float64
		for s := 0; s < nStages; s++ {
			loc := mu[s] + m.Gamma[s]*z
			if v, ok := q.Done[s]; ok {
				d[s] = v
			} else if t, ok := q.Running[s]; ok {
				a := (math.Log(math.Max(t, 1e-4)) - loc) / m.SigmaI[s]
				wt *= NormTail(a)
				d[s] = math.Max(math.Exp(loc+m.SigmaI[s]*TruncNormalAbove(a, rng)), t)
			} else {
				d[s] = math.Exp(loc + m.SigmaI[s]*rng.Normal())
			}
		}
		x[i], w[i] = Total(&d), wt
	}
	return NewDist(x, w)
}

// CommitQuantile is the newsvendor quantile q* = c_late / (c_late + c_early).
func CommitQuantile(costLate, costEarly float64) float64 {
	return costLate / (costLate + costEarly)
}
