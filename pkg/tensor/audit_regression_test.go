package tensor_test

import (
	"math"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestAuditRegressionTensor(t *testing.T) {
	// Order-independent zero-dimension NumElements.
	sZeroLast := tensor.Shape{1 << 30, 1 << 30, 1 << 30, 0}
	if n, err := sZeroLast.NumElements(); err != nil || n != 0 {
		t.Fatalf("NumElements(%s) = %d, %v; want 0, nil", sZeroLast, n, err)
	}
	// Strides on large valid 2D shape without spurious axis-0 overflow.
	s2 := tensor.Shape{1 << 30, 4}
	if st, err := s2.Strides(); err != nil || len(st) != 2 || st[0] != 4 || st[1] != 1 {
		t.Fatalf("Strides(%s) = %v, %v; want [4 1], nil", s2, st, err)
	}
	// Offset overflow guard.
	sBig := tensor.Shape{1 << 30, 1 << 30, 1 << 30}
	if _, err := sBig.Offset((1<<30)-1, (1<<30)-1, (1<<30)-1); err == nil {
		t.Fatalf("expected Offset overflow error for %s", sBig)
	}

	// Quantize NaN determinism & Dequantize MinInt64 ZeroPoint safety.
	qU8, err := tensor.QuantizeUint8([]float32{float32(math.NaN()), 1.0}, tensor.QuantParams{Scale: 0.5, ZeroPoint: 10})
	if err != nil || qU8[0] != 10 || qU8[1] != 12 {
		t.Fatalf("QuantizeUint8(NaN) = %v, %v; want [10 12]", qU8, err)
	}
	qI8, err := tensor.QuantizeInt8([]float32{float32(math.NaN())}, tensor.QuantParams{Scale: 1.0, ZeroPoint: -5})
	if err != nil || qI8[0] != -5 {
		t.Fatalf("QuantizeInt8(NaN) = %v, %v; want [-5]", qI8, err)
	}
	dq, err := tensor.DequantizeUint8([]uint8{1}, tensor.QuantParams{Scale: 1.0, ZeroPoint: math.MinInt64})
	if err != nil || dq[0] <= 0 {
		t.Fatalf("DequantizeUint8(MinInt64 zp) = %v, %v; want positive", dq, err)
	}

	// Argmax with leading NaN selects finite max.
	if idx := tensor.Argmax([]float32{float32(math.NaN()), -5.0, -2.0}); idx != 2 {
		t.Fatalf("Argmax([NaN, -5, -2]) = %d, want 2", idx)
	}

	// SoftmaxInPlace on all -Inf produces uniform distribution instead of NaN.
	negInf := []float32{float32(math.Inf(-1)), float32(math.Inf(-1))}
	tensor.SoftmaxInPlace(negInf)
	if math.IsNaN(float64(negInf[0])) || math.Abs(float64(negInf[0]-0.5)) > 1e-5 {
		t.Fatalf("SoftmaxInPlace([-Inf, -Inf]) = %v, want [0.5 0.5]", negInf)
	}

	// L2NormalizeInPlace leaves +Inf vector untouched rather than corrupting to NaN.
	infVec := []float32{float32(math.Inf(1)), 1.0}
	tensor.L2NormalizeInPlace(infVec)
	if !math.IsInf(float64(infVec[0]), 1) || infVec[1] != 1.0 {
		t.Fatalf("L2NormalizeInPlace(+Inf) corrupted vector: %v", infVec)
	}

	// IoU with NaN coordinates returns 0 instead of NaN.
	nanBox := tensor.Box{YMin: float32(math.NaN()), XMin: 0, YMax: 1, XMax: 1}
	unitBox := tensor.Box{YMin: 0, XMin: 0, YMax: 1, XMax: 1}
	if iou := tensor.IoU(nanBox, unitBox); iou != 0 {
		t.Fatalf("IoU(NaN, unit) = %v, want 0", iou)
	}

	// NMS with NaN scores breaks ties deterministically without panicking.
	dets := tensor.NMS([]tensor.Detection{
		{Box: unitBox, ClassID: 2, Score: float32(math.NaN())},
		{Box: unitBox, ClassID: 1, Score: float32(math.NaN())},
		{Box: unitBox, ClassID: 0, Score: 0.9},
	}, 0.5)
	if len(dets) != 3 || dets[0].ClassID != 0 {
		t.Fatalf("NMS with NaN scores = %+v", dets)
	}

	// Float16/BFloat16 Into round-trip and length mismatch check.
	src := []float32{0.0, 1.5, -2.25, 42.0}
	f16 := make([]tensor.Float16, len(src))
	if err := tensor.Float32ToFloat16Into(f16, src); err != nil {
		t.Fatal(err)
	}
	back16 := make([]float32, len(src))
	if err := tensor.Float16ToFloat32Into(back16, f16); err != nil {
		t.Fatal(err)
	}
	for i := range src {
		if back16[i] != src[i] {
			t.Fatalf("Float16 round-trip[%d] = %v, want %v", i, back16[i], src[i])
		}
	}
	if err := tensor.Float32ToFloat16Into(f16[:2], src); err == nil {
		t.Fatal("expected Float32ToFloat16Into length mismatch error")
	}
}
