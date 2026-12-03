package tensor_test

import (
	"math"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestShapeHelpers(t *testing.T) {
	s := tensor.Shape{1, 224, 224, 3}
	n, err := s.NumElements()
	if err != nil || n != 150528 {
		t.Fatalf("NumElements = %d, %v; want 150528", n, err)
	}
	if nScalar, sErr := tensor.Shape(nil).NumElements(); sErr != nil || nScalar != 1 {
		t.Fatalf("scalar NumElements = %d, %v; want 1", nScalar, sErr)
	}
	if nZero, zErr := (tensor.Shape{2, 0, 5}).NumElements(); zErr != nil || nZero != 0 {
		t.Fatalf("zero-dim NumElements = %d, %v; want 0", nZero, zErr)
	}
	if _, negErr := (tensor.Shape{1, -1}).NumElements(); negErr == nil {
		t.Fatal("expected error for negative dim")
	}
	if _, negAfterZeroErr := (tensor.Shape{0, -1}).NumElements(); negAfterZeroErr == nil {
		t.Fatal("expected error for negative dim after zero axis")
	}
	if _, ovErr := (tensor.Shape{1 << 30, 1 << 30, 1 << 30}).NumElements(); ovErr == nil {
		t.Fatal("expected overflow error")
	}

	strides, err := (tensor.Shape{2, 3, 4}).Strides()
	if err != nil || !slices.Equal(strides, []int{12, 4, 1}) {
		t.Fatalf("Strides = %v, %v; want [12 4 1]", strides, err)
	}
	if scStrides, scErr := tensor.Shape(nil).Strides(); scErr != nil || len(scStrides) != 0 {
		t.Fatalf("scalar Strides = %v, %v; want []", scStrides, scErr)
	}
	if vErr := (tensor.Shape{2, 3, 4}).ValidateLen(24); vErr != nil {
		t.Fatalf("ValidateLen failed: %v", vErr)
	}
	if vErr := (tensor.Shape{2, 3, 4}).ValidateLen(23); vErr == nil {
		t.Fatal("expected ValidateLen mismatch error")
	}
	if vErr := (tensor.Shape{2, 3, 4}).ValidateLen(-1); vErr == nil {
		t.Fatal("expected ValidateLen negative error")
	}

	if s.Rank() != 4 || s.IsScalar() || s.IsDynamic() {
		t.Fatalf("unexpected metadata for %v", s)
	}
	if !(tensor.Shape{}).IsScalar() || !(tensor.Shape{-1, 3}).IsDynamic() {
		t.Fatal("IsScalar / IsDynamic check failed")
	}
	if !s.Equal(s.Clone()) || s.Equal(tensor.Shape{1, 224, 224, 4}) {
		t.Fatal("Equal / Clone check failed")
	}

	// Negative-axis Dim and bounds checks.
	if d, dErr := s.Dim(-1); dErr != nil || d != 3 {
		t.Fatalf("Dim(-1) = %d, %v; want 3", d, dErr)
	}
	if d, dErr := s.Dim(-4); dErr != nil || d != 1 {
		t.Fatalf("Dim(-4) = %d, %v; want 1", d, dErr)
	}
	if _, oobErr := s.Dim(4); oobErr == nil {
		t.Fatal("expected Dim(4) out-of-range error")
	}
	if _, oobErr := s.Dim(-5); oobErr == nil {
		t.Fatal("expected Dim(-5) out-of-range error")
	}

	// Wildcard Match & CheckDims.
	if mErr := s.Match(-1, 224, 224, 3); mErr != nil {
		t.Fatalf("Match wildcard failed: %v", mErr)
	}
	if mErr := tensor.CheckDims(s, 1, -1, -1, 3); mErr != nil {
		t.Fatalf("CheckDims failed: %v", mErr)
	}
	if mErr := s.Match(1, 224, 224); mErr == nil {
		t.Fatal("expected rank mismatch error")
	}
	if mErr := s.Match(1, 224, 128, 3); mErr == nil {
		t.Fatal("expected dim mismatch error")
	}
	if cErr := tensor.CheckDims(nil, 1); cErr == nil {
		t.Fatal("expected nil HasShape error")
	}

	// Zero-alloc Offset.
	sh3 := tensor.Shape{2, 3, 4}
	off, offErr := sh3.Offset(1, 2, 3)
	if offErr != nil || off != 23 {
		t.Fatalf("Offset(1, 2, 3) = %d, %v; want 23", off, offErr)
	}
	if scOff, scErr := tensor.Shape(nil).Offset(); scErr != nil || scOff != 0 {
		t.Fatalf("scalar Offset() = %d, %v; want 0", scOff, scErr)
	}
	if _, badOff := sh3.Offset(1, 2); badOff == nil {
		t.Fatal("expected rank error in Offset")
	}
	if _, badOff := sh3.Offset(1, 3, 0); badOff == nil {
		t.Fatal("expected bounds error in Offset")
	}
	if _, badOff := (tensor.Shape{-1, 4}).Offset(0, 0); badOff == nil {
		t.Fatal("expected dynamic error in Offset")
	}
	allocs := testing.AllocsPerRun(100, func() {
		o, oErr := sh3.Offset(1, 1, 2)
		if oErr != nil || o != 18 {
			t.Fatalf("unexpected Offset=%d err=%v", o, oErr)
		}
	})
	if allocs != 0 {
		t.Fatalf("Shape.Offset allocated %.2f allocs/op, want 0", allocs)
	}

	// String formatting.
	if got := s.String(); got != "[1, 224, 224, 3]" {
		t.Fatalf("Shape.String = %q", got)
	}
	if got := (tensor.Shape{-1, 224, 224, 3}).String(); got != "[?, 224, 224, 3]" {
		t.Fatalf("dynamic Shape.String = %q", got)
	}
	if got := tensor.Shape(nil).String(); got != "[]" {
		t.Fatalf("scalar Shape.String = %q", got)
	}
}

func TestQuantizeDequantize(t *testing.T) {
	qu := tensor.QuantParams{Scale: 0.5, ZeroPoint: 128}
	src := []float32{-100, -1.0, 0.0, 1.25, 100}
	u8, err := tensor.QuantizeUint8(src, qu)
	if err != nil {
		t.Fatal(err)
	}
	wantU8 := []uint8{0, 126, 128, 130, 255}
	if !slices.Equal(u8, wantU8) {
		t.Fatalf("QuantizeUint8 = %v, want %v", u8, wantU8)
	}
	deqU8, err := tensor.DequantizeUint8(u8, qu)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(deqU8[2]-0)) > 1e-6 || math.Abs(float64(deqU8[1]-(-1.0))) > 1e-6 {
		t.Fatalf("DequantizeUint8 = %v", deqU8)
	}

	qi := tensor.QuantParams{Scale: 0.25, ZeroPoint: -10}
	i8, err := tensor.QuantizeInt8([]float32{-100, -1.0, 0, 100}, qi)
	if err != nil {
		t.Fatal(err)
	}
	wantI8 := []int8{-128, -14, -10, 127}
	if !slices.Equal(i8, wantI8) {
		t.Fatalf("QuantizeInt8 = %v, want %v", i8, wantI8)
	}
	deqI8, err := tensor.DequantizeInt8(i8, qi)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(deqI8[2])) > 1e-6 {
		t.Fatalf("DequantizeInt8[2] = %v, want 0", deqI8[2])
	}

	if _, badErr := tensor.QuantizeUint8(src, tensor.QuantParams{Scale: 0}); badErr == nil {
		t.Fatal("expected error for zero scale")
	}
	if intoErr := tensor.DequantizeInt8Into(make([]float32, 1), i8, qi); intoErr == nil {
		t.Fatal("expected length mismatch error")
	}
}

func TestOpsAndNMS(t *testing.T) {
	// Softmax stability on large logits.
	probs := tensor.Softmax([]float32{1000, 1001, 999})
	var sum float64
	for _, p := range probs {
		sum += float64(p)
	}
	if math.Abs(sum-1.0) > 1e-5 || tensor.Argmax(probs) != 1 {
		t.Fatalf("Softmax/Argmax unexpected: probs=%v sum=%v", probs, sum)
	}

	// Tie-breaking for Argmax and TopK.
	scores := []float32{0.5, 0.9, 0.9, 0.2}
	if got := tensor.Argmax(scores); got != 1 {
		t.Fatalf("Argmax tie-break = %d, want 1", got)
	}
	top2 := tensor.TopK(scores, 2)
	wantTop2 := []tensor.ScoredIndex{{Index: 1, Score: 0.9}, {Index: 2, Score: 0.9}}
	if !slices.Equal(top2, wantTop2) {
		t.Fatalf("TopK = %+v, want %+v", top2, wantTop2)
	}
	if tensor.Argmax(nil) != -1 || tensor.TopK(scores, 0) != nil {
		t.Fatal("empty edge cases failed")
	}

	// L2Normalize & CosineSimilarity.
	normed := tensor.L2Normalize([]float32{3, 4})
	if math.Abs(float64(normed[0]-0.6)) > 1e-6 || math.Abs(float64(normed[1]-0.8)) > 1e-6 {
		t.Fatalf("L2Normalize = %v, want [0.6 0.8]", normed)
	}
	zero := tensor.L2Normalize([]float32{0, 0})
	if !slices.Equal(zero, []float32{0, 0}) {
		t.Fatalf("zero norm vector mutated: %v", zero)
	}
	cos, err := tensor.CosineSimilarity([]float32{1, 0}, []float32{0, 1})
	if err != nil || cos != 0 {
		t.Fatalf("CosineSimilarity orthogonal = %v, %v", cos, err)
	}
	cosSame, err := tensor.CosineSimilarity([]float32{2, 0}, []float32{5, 0})
	if err != nil || math.Abs(float64(cosSame-1.0)) > 1e-6 {
		t.Fatalf("CosineSimilarity parallel = %v, %v", cosSame, err)
	}
	if _, misErr := tensor.CosineSimilarity([]float32{1}, []float32{1, 2}); misErr == nil {
		t.Fatal("expected error for mismatched vector lengths")
	}

	// IoU & NMS (per-class vs class-agnostic).
	b1 := tensor.Box{YMin: 0, XMin: 0, YMax: 10, XMax: 10}
	b2 := tensor.Box{YMin: 1, XMin: 1, YMax: 10, XMax: 10}
	if iou := tensor.IoU(b1, b2); iou <= 0.7 || iou >= 0.9 {
		t.Fatalf("unexpected IoU %v", iou)
	}
	dets := []tensor.Detection{
		{Box: b1, ClassID: 0, Score: 0.9},
		{Box: b2, ClassID: 0, Score: 0.7}, // suppressed by b1
		{Box: b2, ClassID: 1, Score: 0.8}, // different class -> kept by per-class NMS
	}
	perClass := tensor.NMS(dets, 0.5)
	if len(perClass) != 2 || perClass[0].Score != 0.9 || perClass[1].ClassID != 1 {
		t.Fatalf("per-class NMS = %+v", perClass)
	}
	agnostic := tensor.NMSClassAgnostic(dets, 0.5)
	if len(agnostic) != 1 || agnostic[0].Score != 0.9 {
		t.Fatalf("class-agnostic NMS = %+v", agnostic)
	}
}

func TestTopKEdgeCases(t *testing.T) {
	nan := float32(math.NaN())
	scores := []float32{0.2, nan, 0.8, 0.5, 0.8, 0.9, 0.5, nan}

	// k < len(v): verify order, tie-breaking by lowest index, NaNs ranked last, and exact cap == k.
	top4 := tensor.TopK(scores, 4)
	wantTop4 := []tensor.ScoredIndex{
		{Index: 5, Score: 0.9},
		{Index: 2, Score: 0.8},
		{Index: 4, Score: 0.8},
		{Index: 3, Score: 0.5},
	}
	if !slices.Equal(top4, wantTop4) {
		t.Fatalf("TopK(4) = %+v, want %+v", top4, wantTop4)
	}
	if cap(top4) != 4 {
		t.Fatalf("cap(TopK(4)) = %d, want 4", cap(top4))
	}

	// Verify k == 1 edge case.
	top1 := tensor.TopK(scores, 1)
	wantTop1 := []tensor.ScoredIndex{{Index: 5, Score: 0.9}}
	if !slices.Equal(top1, wantTop1) || cap(top1) != 1 {
		t.Fatalf("TopK(1) = %+v (cap=%d), want %+v", top1, cap(top1), wantTop1)
	}

	// Verify k == len(v) and NaNs at the tail in ascending index order.
	all := tensor.TopK(scores, len(scores)+5)
	if len(all) != len(scores) || cap(all) != len(scores) {
		t.Fatalf("TopK(all) len=%d cap=%d, want %d", len(all), cap(all), len(scores))
	}
	for i := range len(scores) - 2 {
		if math.IsNaN(float64(all[i].Score)) {
			t.Fatalf("unexpected NaN before tail at %d: %+v", i, all)
		}
	}
	if !math.IsNaN(float64(all[6].Score)) || all[6].Index != 1 || !math.IsNaN(float64(all[7].Score)) || all[7].Index != 7 {
		t.Fatalf("expected trailing NaNs ordered by index (1, 7), got %+v", all[6:])
	}
}

func BenchmarkTopK(b *testing.B) {
	cases := []struct {
		name string
		n    int
		k    int
	}{
		{name: "N1001_K5", n: 1001, k: 5},
		{name: "N32000_K10", n: 32000, k: 10},
	}
	for _, tc := range cases {
		scores := make([]float32, tc.n)
		for i := range scores {
			scores[i] = float32((i*17+31)%1000) / 1000.0
		}
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				out := tensor.TopK(scores, tc.k)
				if len(out) != tc.k {
					b.Fatalf("len=%d, want %d", len(out), tc.k)
				}
			}
		})
	}
}
