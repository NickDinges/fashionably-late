// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

package main

import (
	"math"
	"sort"
)

// erfc after Numerical Recipes (erfcc), relative error < 1.2e-7. Implemented
// identically in all three languages (PHP has no erfc).
func erfc(x float64) float64 {
	z := math.Abs(x)
	t := 1 / (1 + 0.5*z)
	ans := t * math.Exp(-z*z-1.26551223+t*(1.00002368+t*(0.37409196+t*(0.09678418+
		t*(-0.18628806+t*(0.27886807+t*(-1.13520398+t*(1.48851587+
			t*(-0.82215223+t*0.17087277)))))))))
	if x >= 0 {
		return ans
	}
	return 2 - ans
}

// NormTail = P(Z > a), numerically stable for large a.
func NormTail(a float64) float64 { return 0.5 * erfc(a/math.Sqrt2) }

// NormInv is the standard normal quantile function (Acklam's algorithm).
func NormInv(p float64) float64 {
	a := [6]float64{-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
		1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00}
	b := [5]float64{-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
		6.680131188771972e+01, -1.328068155288572e+01}
	c := [6]float64{-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
		-2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00}
	d := [4]float64{7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
		3.754408661907416e+00}
	const plow = 0.02425
	if p < plow {
		q := math.Sqrt(-2 * math.Log(p))
		return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q + c[5]) /
			((((d[0]*q+d[1])*q+d[2])*q+d[3])*q + 1)
	}
	if p > 1-plow {
		return -NormInv(1 - p)
	}
	q := p - 0.5
	r := q * q
	return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r + a[5]) * q /
		(((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r + 1)
}

// TruncNormalAbove draws ε ~ N(0,1) | ε > a via the inverse CDF of the upper tail.
func TruncNormalAbove(a float64, rng *RNG) float64 {
	tail := NormTail(a)
	u := rng.Float()
	if tail < 1e-12 { // extreme tail: exponential approximation
		return a - math.Log(u)/math.Max(a, 1e-6)
	}
	return -NormInv(tail * u)
}

// Dist is a weighted sample of the total lead time (weights come from
// likelihood weighting when conditioning on running stages).
type Dist struct {
	X, W []float64 // sorted by X
	cum  []float64 // cumulative normalised weights
	ESS  float64
}

func NewDist(x, w []float64) *Dist {
	idx := make([]int, len(x))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool { return x[idx[i]] < x[idx[j]] })
	d := &Dist{X: make([]float64, len(x)), W: make([]float64, len(x)), cum: make([]float64, len(x))}
	var sw, sw2 float64
	for i, k := range idx {
		d.X[i], d.W[i] = x[k], w[k]
		sw += w[k]
		sw2 += w[k] * w[k]
	}
	acc := 0.0
	for i := range d.W {
		acc += d.W[i]
		d.cum[i] = acc / sw
	}
	d.ESS = sw * sw / sw2
	return d
}

// Quantile returns the smallest x with F(x) >= q.
func (d *Dist) Quantile(q float64) float64 {
	i := sort.SearchFloat64s(d.cum, q-1e-12)
	if i >= len(d.X) {
		i = len(d.X) - 1
	}
	return d.X[i]
}

// CDF returns P(duration <= w).
func (d *Dist) CDF(w float64) float64 {
	i := sort.Search(len(d.X), func(i int) bool { return d.X[i] > w })
	if i == 0 {
		return 0
	}
	return d.cum[i-1]
}

// CRPS for unweighted samples (the backtest runs without conditioning).
func (d *Dist) CRPS(y float64) float64 {
	n := float64(len(d.X))
	var s1, s2 float64
	for i, x := range d.X {
		s1 += math.Abs(x - y)
		s2 += (2*float64(i+1) - n - 1) * x
	}
	return s1/n - s2/(n*n)
}

func Pinball(y, qv, q float64) float64 {
	if y >= qv {
		return q * (y - qv)
	}
	return (1 - q) * (qv - y)
}
