// Copyright (c) 2026 Nick Dinges. Licensed under the MIT License, see LICENSE.

package main

import "math"

// RNG is Marsaglia's xorshift128 (32-bit shifts and XOR only). Chosen so that
// PHP, Go and Rust produce exactly the same sequence for the same seed.
type RNG struct{ x, y, z, w uint32 }

func NewRNG(seed uint64) *RNG {
	r := &RNG{uint32(seed) ^ 123456789, uint32(seed>>32) ^ 362436069, 521288629, 88675123}
	for i := 0; i < 64; i++ {
		r.next()
	}
	return r
}

func (r *RNG) next() uint32 {
	t := r.x ^ (r.x << 11)
	r.x, r.y, r.z = r.y, r.z, r.w
	r.w = r.w ^ (r.w >> 19) ^ (t ^ (t >> 8))
	return r.w
}

// Float returns a uniform draw on (0,1) with 53-bit resolution.
func (r *RNG) Float() float64 {
	a := r.next() >> 5
	b := r.next() >> 6
	return (float64(a)*67108864.0 + float64(b) + 0.5) / 9007199254740992.0
}

// Normal uses Box-Muller (cosine branch only, always consumes two floats).
func (r *RNG) Normal() float64 {
	u1 := r.Float()
	u2 := r.Float()
	return math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)
}
