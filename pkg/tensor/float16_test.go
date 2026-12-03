package tensor_test

import (
	"math"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestFloat16ExhaustiveAllBitPatterns(t *testing.T) {
	for raw := range 1 << 16 {
		bits := uint16(raw)
		h := tensor.Float16FromBits(bits)
		if h.Bits() != bits {
			t.Fatalf("Bits() = 0x%04x, want 0x%04x", h.Bits(), bits)
		}
		f := h.Float32()
		rt := tensor.Float16FromFloat32(f)
		if h.IsNaN() {
			if !math.IsNaN(float64(f)) || !rt.IsNaN() {
				t.Fatalf("0x%04x NaN round-trip failed: f=%v rt=0x%04x", bits, f, rt.Bits())
			}
			continue
		}
		if math.IsNaN(float64(f)) {
			t.Fatalf("non-NaN 0x%04x promoted to NaN", bits)
		}
		if rt.Bits() != bits {
			t.Fatalf("0x%04x (%g) round-trip = 0x%04x", bits, f, rt.Bits())
		}
	}
}

func TestBFloat16ExhaustiveAllBitPatterns(t *testing.T) {
	for raw := range 1 << 16 {
		bits := uint16(raw)
		b := tensor.BFloat16FromBits(bits)
		if b.Bits() != bits {
			t.Fatalf("Bits() = 0x%04x, want 0x%04x", b.Bits(), bits)
		}
		f := b.Float32()
		rt := tensor.BFloat16FromFloat32(f)
		if b.IsNaN() {
			if !math.IsNaN(float64(f)) || !rt.IsNaN() {
				t.Fatalf("0x%04x NaN round-trip failed: f=%v rt=0x%04x", bits, f, rt.Bits())
			}
			continue
		}
		if math.IsNaN(float64(f)) {
			t.Fatalf("non-NaN 0x%04x promoted to NaN", bits)
		}
		if rt.Bits() != bits {
			t.Fatalf("0x%04x (%g) round-trip = 0x%04x", bits, f, rt.Bits())
		}
	}
}

func TestHalfPrecisionRoundingAndSpecials(t *testing.T) {
	// Binary16 boundary cases.
	f16Cases := []struct {
		name string
		in   float32
		want uint16
	}{
		{"+0", 0, 0x0000},
		{"-0", float32(math.Copysign(0, -1)), 0x8000},
		{"1.0", 1.0, 0x3C00},
		{"-2.0", -2.0, 0xC000},
		{"max_normal", 65504.0, 0x7BFF},
		{"round_down_to_max_normal", 65519.0, 0x7BFF},
		{"round_tie_overflow_to_inf", 65520.0, 0x7C00},
		{"-inf", float32(math.Inf(-1)), 0xFC00},
		{"tie_to_even_even_lsb", 1.0 + float32(math.Exp2(-11)), 0x3C00},
		{"tie_to_even_odd_lsb", 1.0 + float32(math.Exp2(-10)) + float32(math.Exp2(-11)), 0x3C02},
		{"smallest_subnormal", float32(math.Exp2(-24)), 0x0001},
		{"halfway_underflow_tie_even", float32(math.Exp2(-25)), 0x0000},
		{"above_halfway_subnormal", float32(math.Exp2(-25)) * 1.001, 0x0001},
		{"subnormal_carry_to_normal", float32(math.Exp2(-14) - math.Exp2(-25)), 0x0400},
	}
	for _, tc := range f16Cases {
		if got := tensor.Float16FromFloat32(tc.in).Bits(); got != tc.want {
			t.Errorf("Float16(%s = %g) = 0x%04x, want 0x%04x", tc.name, tc.in, got, tc.want)
		}
	}

	if !tensor.Float16FromBits(0x7C00).IsInf(1) || tensor.Float16FromBits(0x7C00).IsInf(-1) || !tensor.Float16FromBits(0x7C00).IsInf(0) {
		t.Fatal("Float16 +Inf IsInf failed")
	}
	if !tensor.Float16FromBits(0xFC00).IsInf(-1) || tensor.Float16FromBits(0xFC00).IsInf(1) || !tensor.Float16FromBits(0xFC00).IsInf(0) {
		t.Fatal("Float16 -Inf IsInf failed")
	}
	if got := tensor.Float16FromFloat32(1.5).String(); got != "1.5" {
		t.Fatalf("Float16(1.5).String() = %q", got)
	}

	// BFloat16 tie-to-even, overflow, and low-payload NaN preservation.
	bfTieEven := math.Float32frombits(0x3F808000)
	if got := tensor.BFloat16FromFloat32(bfTieEven).Bits(); got != 0x3F80 {
		t.Fatalf("BFloat16 tie-to-even = 0x%04x, want 0x3F80", got)
	}
	bfTieOdd := math.Float32frombits(0x3F818000)
	if got := tensor.BFloat16FromFloat32(bfTieOdd).Bits(); got != 0x3F82 {
		t.Fatalf("BFloat16 tie-to-odd = 0x%04x, want 0x3F82", got)
	}
	if got := tensor.BFloat16FromFloat32(math.MaxFloat32); !got.IsInf(1) {
		t.Fatalf("BFloat16(MaxFloat32) = 0x%04x, want +Inf", got.Bits())
	}
	if got := tensor.BFloat16FromFloat32(-math.MaxFloat32); !got.IsInf(-1) {
		t.Fatalf("BFloat16(-MaxFloat32) = 0x%04x, want -Inf", got.Bits())
	}
	if !tensor.BFloat16FromBits(0x7F80).IsInf(0) || tensor.BFloat16FromBits(0xFF80).IsInf(1) {
		t.Fatal("BFloat16 IsInf failed")
	}
	lowPayloadNaN := math.Float32frombits(0x7F800001)
	if got := tensor.BFloat16FromFloat32(lowPayloadNaN); !got.IsNaN() {
		t.Fatalf("BFloat16 lost low-payload NaN: 0x%04x", got.Bits())
	}
	if got := tensor.BFloat16FromFloat32(1.5).String(); got != "1.5" {
		t.Fatalf("BFloat16(1.5).String() = %q", got)
	}
}

func TestHalfPrecisionSliceConverters(t *testing.T) {
	src := []float32{-1.5, 0, 1.5, 4.0}

	f16 := tensor.Float32ToFloat16(src)
	f32 := tensor.Float16ToFloat32(f16)
	if !slices.Equal(f32, src) {
		t.Fatalf("Float16 slice round-trip = %v, want %v", f32, src)
	}

	bf16 := tensor.Float32ToBFloat16(src)
	bf32 := tensor.BFloat16ToFloat32(bf16)
	if !slices.Equal(bf32, src) {
		t.Fatalf("BFloat16 slice round-trip = %v, want %v", bf32, src)
	}

	if tensor.Float32ToFloat16(nil) != nil || tensor.Float16ToFloat32(nil) != nil ||
		tensor.Float32ToBFloat16(nil) != nil || tensor.BFloat16ToFloat32(nil) != nil {
		t.Fatal("expected nil on empty input slice")
	}

	// Allocation-free *Into converters.
	dstF16 := make([]tensor.Float16, len(src))
	dstF32 := make([]float32, len(src))
	dstBF16 := make([]tensor.BFloat16, len(src))
	if allocs := testing.AllocsPerRun(50, func() {
		if err := tensor.Float32ToFloat16Into(dstF16, src); err != nil {
			t.Fatal(err)
		}
		if err := tensor.Float16ToFloat32Into(dstF32, dstF16); err != nil {
			t.Fatal(err)
		}
		if err := tensor.Float32ToBFloat16Into(dstBF16, src); err != nil {
			t.Fatal(err)
		}
		if err := tensor.BFloat16ToFloat32Into(dstF32, dstBF16); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("*Into converters allocated %.2f allocs/op, want 0", allocs)
	}

	if err := tensor.Float32ToFloat16Into(make([]tensor.Float16, 1), src); err == nil {
		t.Fatal("expected length mismatch error")
	}
	if err := tensor.Float16ToFloat32Into(make([]float32, 1), f16); err == nil {
		t.Fatal("expected length mismatch error")
	}
	if err := tensor.Float32ToBFloat16Into(make([]tensor.BFloat16, 1), src); err == nil {
		t.Fatal("expected length mismatch error")
	}
	if err := tensor.BFloat16ToFloat32Into(make([]float32, 1), bf16); err == nil {
		t.Fatal("expected length mismatch error")
	}
}
