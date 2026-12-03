package tensor_test

import (
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestTensorConstructorsAndAccessors(t *testing.T) {
	dims := []int32{2, 3}
	ten, err := tensor.New([]float32{1, 2, 3, 4, 5, 6}, dims...)
	if err != nil {
		t.Fatalf("tensor.New: %v", err)
	}
	dims[0] = 99 // caller mutation must not affect Tensor.Shape
	if !ten.Shape.Equal(tensor.Shape{2, 3}) || ten.Rank() != 2 || ten.Len() != 6 || ten.Empty() {
		t.Fatalf("unexpected tensor metadata: %+v", ten)
	}
	if err = tensor.CheckDims(ten, 2, -1); err != nil {
		t.Fatalf("CheckDims(ten): %v", err)
	}

	// Scalar New.
	sc, err := tensor.New([]float32{42})
	if err != nil || !sc.Shape.IsScalar() || sc.Rank() != 0 {
		t.Fatalf("scalar New failed: %+v, %v", sc, err)
	}
	if v, scErr := sc.At(); scErr != nil || v != 42 {
		t.Fatalf("scalar At() = %v, %v", v, scErr)
	}

	if _, err = tensor.New([]float32{1, 2}, 2, 3); err == nil {
		t.Fatal("expected shape mismatch error")
	}
	if _, err = tensor.New([]float32{1}, -1); err == nil {
		t.Fatal("expected negative dim error")
	}

	z, err := tensor.Zeros[tensor.Float16](2, 2)
	if err != nil || !z.Shape.Equal(tensor.Shape{2, 2}) || z.Len() != 4 {
		t.Fatalf("Zeros[Float16] = %+v, %v", z, err)
	}
	if _, err = tensor.Zeros[float32](2, -1); err == nil {
		t.Fatal("expected Zeros dynamic dim error")
	}

	// Nested constructors: 1D..4D + jagged/empty edge cases.
	t1 := tensor.From1D([]string{"hello", "world"})
	if !t1.Shape.Equal(tensor.Shape{2}) || t1.Data[1] != "world" {
		t.Fatalf("From1D = %+v", t1)
	}
	t2, err := tensor.From2D([][]int32{{1, 2, 3}, {4, 5, 6}})
	if err != nil || !t2.Shape.Equal(tensor.Shape{2, 3}) {
		t.Fatalf("From2D = %+v, %v", t2, err)
	}
	if v, aErr := t2.At(1, 2); aErr != nil || v != 6 {
		t.Fatalf("From2D.At(1, 2) = %d, %v", v, aErr)
	}
	if _, err = tensor.From2D([][]int32{{1, 2}, {3}}); err == nil {
		t.Fatal("expected jagged 2D error")
	}

	t3, err := tensor.From3D([][][]int32{{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}})
	if err != nil || !t3.Shape.Equal(tensor.Shape{2, 2, 2}) {
		t.Fatalf("From3D = %+v, %v", t3, err)
	}
	if v, aErr := t3.At(1, 0, 1); aErr != nil || v != 6 {
		t.Fatalf("From3D.At(1, 0, 1) = %d, %v", v, aErr)
	}
	if _, err = tensor.From3D([][][]int32{{{1, 2}}, {{1}}}); err == nil {
		t.Fatal("expected jagged 3D inner error")
	}
	if _, err = tensor.From3D([][][]int32{{}, {{1}}}); err == nil {
		t.Fatal("expected jagged 3D empty-vs-nonempty error")
	}

	t4, err := tensor.From4D([][][][]float32{{{{1, 2}}}, {{{3, 4}}}})
	if err != nil || !t4.Shape.Equal(tensor.Shape{2, 1, 1, 2}) {
		t.Fatalf("From4D = %+v, %v", t4, err)
	}
	if v, aErr := t4.At(1, 0, 0, 1); aErr != nil || v != 4 {
		t.Fatalf("From4D.At(1, 0, 0, 1) = %v, %v", v, aErr)
	}
	if _, err = tensor.From4D([][][][]float32{{{{1}}}, {{{1, 2}}}}); err == nil {
		t.Fatal("expected jagged 4D error")
	}
	empty4, err := tensor.From4D([][][][]float32(nil))
	if err != nil || !empty4.Empty() || !empty4.Shape.Equal(tensor.Shape{0, 0, 0, 0}) {
		t.Fatalf("empty From4D = %+v, %v", empty4, err)
	}

	// Zero-alloc At & Set.
	if err = ten.Set(99, 1, 1); err != nil {
		t.Fatal(err)
	}
	if v, _ := ten.At(1, 1); v != 99 {
		t.Fatalf("Set did not update element: got %v", v)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		if sErr := ten.Set(5, 1, 1); sErr != nil {
			t.Fatal(sErr)
		}
		v, aErr := ten.At(1, 1)
		if aErr != nil || v != 5 {
			t.Fatalf("At=%v err=%v", v, aErr)
		}
	}); allocs != 0 {
		t.Fatalf("At/Set allocated %.2f allocs/op, want 0", allocs)
	}

	// Malformed literal guard (Offset >= len(Data)).
	bad := tensor.Tensor[float32]{Data: []float32{1}, Shape: tensor.Shape{2, 2}}
	if _, err = bad.At(1, 1); err == nil {
		t.Fatal("expected bounds error for malformed literal")
	}
	if err = bad.Set(2, 1, 1); err == nil {
		t.Fatal("expected Set bounds error for malformed literal")
	}
}

func TestTensorReshapeSliceClone(t *testing.T) {
	base, err := tensor.New([]float32{0, 1, 2, 3, 4, 5}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}

	// Zero-copy Reshape with -1 inference.
	r, err := base.Reshape(3, -1)
	if err != nil || !r.Shape.Equal(tensor.Shape{3, 2}) {
		t.Fatalf("Reshape(3, -1) = %+v, %v", r, err)
	}
	r.Data[0] = 42
	if base.Data[0] != 42 {
		t.Fatal("Reshape copied instead of aliasing Data")
	}
	base.Data[0] = 0

	// Error cases for Reshape.
	for _, dims := range [][]int32{{-1, -1}, {-2, 3}, {-1, 0}, {4, -1}, {2, 2}} {
		if _, rErr := base.Reshape(dims...); rErr == nil {
			t.Fatalf("Reshape(%v) expected error", dims)
		}
	}

	// Zero-copy & zero-alloc Slice.
	row1, err := base.Slice(1)
	if err != nil || !row1.Shape.Equal(tensor.Shape{3}) || !slices.Equal(row1.Data, []float32{3, 4, 5}) {
		t.Fatalf("Slice(1) = %+v, %v", row1, err)
	}
	// Three-index isolation on both Data and Shape.
	_ = append(row1.Data, 999)
	_ = append(row1.Shape, 777)
	if base.Data[0] != 0 || len(base.Shape) != 2 {
		t.Fatal("Slice append mutated parent")
	}

	// 1D Slice -> rank-0 scalar.
	s0, err := row1.Slice(2)
	if err != nil || !s0.Shape.IsScalar() || s0.Data[0] != 5 {
		t.Fatalf("1D Slice(2) = %+v, %v", s0, err)
	}
	if _, err = s0.Slice(0); err == nil {
		t.Fatal("expected error slicing scalar tensor")
	}

	if allocs := testing.AllocsPerRun(50, func() {
		sub, sErr := base.Slice(0)
		if sErr != nil || sub.Data[2] != 2 {
			t.Fatalf("Slice=%+v err=%v", sub, sErr)
		}
	}); allocs != 0 {
		t.Fatalf("Tensor.Slice allocated %.2f allocs/op, want 0", allocs)
	}

	// SliceRange.
	rng, err := base.SliceRange(0, 1)
	if err != nil || !rng.Shape.Equal(tensor.Shape{1, 3}) || !slices.Equal(rng.Data, []float32{0, 1, 2}) {
		t.Fatalf("SliceRange(0, 1) = %+v, %v", rng, err)
	}
	if _, err = base.SliceRange(1, 3); err == nil {
		t.Fatal("expected out-of-range SliceRange error")
	}

	// Clone independence + String.
	cloned := base.Clone()
	cloned.Data[0] = -1
	cloned.Shape[0] = 99
	if base.Data[0] != 0 || base.Shape[0] != 2 {
		t.Fatal("Clone shared backing memory")
	}
	if got := base.String(); got != "Tensor[float32][2, 3]" {
		t.Fatalf("Tensor.String() = %q", got)
	}
}
