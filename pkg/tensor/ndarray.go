package tensor

import (
	"fmt"
	"math"
	"slices"
)

// Scalar constrains fixed-width primitive element types supported across
// Tensor[T] and native litert TensorBuffer APIs.
type Scalar interface {
	float32 | float64 |
		Float16 | BFloat16 |
		int8 | uint8 | int16 | uint16 | int32 | uint32 | int64 | uint64 |
		bool
}

// Element constrains all Go element types storable in a pure-Go Tensor[T],
// including variable-length strings.
type Element interface {
	Scalar | string
}

// Tensor is a lightweight, GC-managed shaped value pairing flat row-major Data
// with its Shape. It carries no native handles and does not require Close.
type Tensor[T Element] struct {
	Data  []T
	Shape Shape
}

// New constructs a Tensor[T] wrapping data with dimensions dims zero-copy after
// verifying that len(data) matches the element count of dims.
func New[T Element](data []T, dims ...int32) (Tensor[T], error) {
	shape := Shape(slices.Clone(dims))
	if err := shape.ValidateLen(len(data)); err != nil {
		return Tensor[T]{}, err
	}
	return Tensor[T]{Data: data, Shape: shape}, nil
}

// Zeros allocates a zero-initialized Tensor[T] with shape dims.
func Zeros[T Element](dims ...int32) (Tensor[T], error) {
	shape := Shape(slices.Clone(dims))
	n, err := shape.NumElements()
	if err != nil {
		return Tensor[T]{}, err
	}
	return Tensor[T]{Data: make([]T, n), Shape: shape}, nil
}

// From1D wraps a 1D slice v in a Tensor[T] without copying.
func From1D[T Element](v []T) Tensor[T] {
	return Tensor[T]{
		Data:  v,
		Shape: Shape{int32(len(v))},
	}
}

func checkDimInt32(axis, d int) error {
	if d > math.MaxInt32 {
		return fmt.Errorf("tensor: dimension %d at axis %d overflows int32", d, axis)
	}
	return nil
}

// From2D copies a rectangular nested slice v into a contiguous 2D Tensor[T].
func From2D[T Element](v [][]T) (Tensor[T], error) {
	d0 := len(v)
	if err := checkDimInt32(0, d0); err != nil {
		return Tensor[T]{}, err
	}
	if d0 == 0 {
		return Tensor[T]{Shape: Shape{0, 0}}, nil
	}
	d1 := len(v[0])
	if err := checkDimInt32(1, d1); err != nil {
		return Tensor[T]{}, err
	}
	for i := 1; i < d0; i++ {
		if len(v[i]) != d1 {
			return Tensor[T]{}, fmt.Errorf("tensor: jagged 2D slice at index %d: got length %d, want %d", i, len(v[i]), d1)
		}
	}
	shape := Shape{int32(d0), int32(d1)}
	n, err := shape.NumElements()
	if err != nil {
		return Tensor[T]{}, err
	}
	data := make([]T, n)
	off := 0
	for _, row := range v {
		copy(data[off:off+d1], row)
		off += d1
	}
	return Tensor[T]{Data: data, Shape: shape}, nil
}

// From3D copies a rectangular 3D nested slice v into a contiguous 3D Tensor[T].
func From3D[T Element](v [][][]T) (Tensor[T], error) {
	d0 := len(v)
	if err := checkDimInt32(0, d0); err != nil {
		return Tensor[T]{}, err
	}
	if d0 == 0 {
		return Tensor[T]{Shape: Shape{0, 0, 0}}, nil
	}
	d1 := len(v[0])
	if err := checkDimInt32(1, d1); err != nil {
		return Tensor[T]{}, err
	}
	for i := 1; i < d0; i++ {
		if len(v[i]) != d1 {
			return Tensor[T]{}, fmt.Errorf("tensor: jagged 3D slice at index %d: got length %d, want %d", i, len(v[i]), d1)
		}
	}
	if d1 == 0 {
		return Tensor[T]{Shape: Shape{int32(d0), 0, 0}}, nil
	}
	d2 := len(v[0][0])
	if err := checkDimInt32(2, d2); err != nil {
		return Tensor[T]{}, err
	}
	for i := range d0 {
		for j := range d1 {
			if len(v[i][j]) != d2 {
				return Tensor[T]{}, fmt.Errorf("tensor: jagged 3D slice at [%d][%d]: got length %d, want %d", i, j, len(v[i][j]), d2)
			}
		}
	}
	shape := Shape{int32(d0), int32(d1), int32(d2)}
	n, err := shape.NumElements()
	if err != nil {
		return Tensor[T]{}, err
	}
	data := make([]T, n)
	off := 0
	for i := range d0 {
		for j := range d1 {
			copy(data[off:off+d2], v[i][j])
			off += d2
		}
	}
	return Tensor[T]{Data: data, Shape: shape}, nil
}

// From4D copies a rectangular 4D nested slice v into a contiguous 4D Tensor[T].
func From4D[T Element](v [][][][]T) (Tensor[T], error) {
	d0 := len(v)
	if err := checkDimInt32(0, d0); err != nil {
		return Tensor[T]{}, err
	}
	if d0 == 0 {
		return Tensor[T]{Shape: Shape{0, 0, 0, 0}}, nil
	}
	d1 := len(v[0])
	if err := checkDimInt32(1, d1); err != nil {
		return Tensor[T]{}, err
	}
	for i := 1; i < d0; i++ {
		if len(v[i]) != d1 {
			return Tensor[T]{}, fmt.Errorf("tensor: jagged 4D slice at index %d: got length %d, want %d", i, len(v[i]), d1)
		}
	}
	if d1 == 0 {
		return Tensor[T]{Shape: Shape{int32(d0), 0, 0, 0}}, nil
	}
	d2 := len(v[0][0])
	if err := checkDimInt32(2, d2); err != nil {
		return Tensor[T]{}, err
	}
	for i := range d0 {
		for j := range d1 {
			if len(v[i][j]) != d2 {
				return Tensor[T]{}, fmt.Errorf("tensor: jagged 4D slice at [%d][%d]: got length %d, want %d", i, j, len(v[i][j]), d2)
			}
		}
	}
	if d2 == 0 {
		return Tensor[T]{Shape: Shape{int32(d0), int32(d1), 0, 0}}, nil
	}
	d3 := len(v[0][0][0])
	if err := checkDimInt32(3, d3); err != nil {
		return Tensor[T]{}, err
	}
	for i := range d0 {
		for j := range d1 {
			for k := range d2 {
				if len(v[i][j][k]) != d3 {
					return Tensor[T]{}, fmt.Errorf("tensor: jagged 4D slice at [%d][%d][%d]: got length %d, want %d", i, j, k, len(v[i][j][k]), d3)
				}
			}
		}
	}
	shape := Shape{int32(d0), int32(d1), int32(d2), int32(d3)}
	n, err := shape.NumElements()
	if err != nil {
		return Tensor[T]{}, err
	}
	data := make([]T, n)
	off := 0
	for i := range d0 {
		for j := range d1 {
			for k := range d2 {
				copy(data[off:off+d3], v[i][j][k])
				off += d3
			}
		}
	}
	return Tensor[T]{Data: data, Shape: shape}, nil
}

// TensorShape implements HasShape.
func (t Tensor[T]) TensorShape() Shape { return t.Shape }

// Rank returns the number of dimensions in t.Shape.
func (t Tensor[T]) Rank() int { return len(t.Shape) }

// Len returns len(t.Data).
func (t Tensor[T]) Len() int { return len(t.Data) }

// Empty reports whether len(t.Data) == 0.
func (t Tensor[T]) Empty() bool { return len(t.Data) == 0 }

// At returns the element at row-major coordinates indices without heap allocations.
func (t Tensor[T]) At(indices ...int) (T, error) {
	var zero T
	off, err := t.Shape.Offset(indices...)
	if err != nil {
		return zero, err
	}
	if off < 0 || off >= len(t.Data) {
		return zero, fmt.Errorf("tensor: offset %d exceeds data length %d for shape %s", off, len(t.Data), t.Shape.String())
	}
	return t.Data[off], nil
}

// Set assigns val at row-major coordinates indices without heap allocations.
func (t Tensor[T]) Set(val T, indices ...int) error {
	off, err := t.Shape.Offset(indices...)
	if err != nil {
		return err
	}
	if off < 0 || off >= len(t.Data) {
		return fmt.Errorf("tensor: offset %d exceeds data length %d for shape %s", off, len(t.Data), t.Shape.String())
	}
	t.Data[off] = val
	return nil
}

// Reshape returns a zero-copy view sharing t.Data with dimensions dims.
// At most one dimension may be -1, in which case it is inferred from len(t.Data).
func (t Tensor[T]) Reshape(dims ...int32) (Tensor[T], error) {
	newShape := Shape(slices.Clone(dims))
	inferAxis := -1
	knownProd := 1
	hasZero := false

	for i, d := range newShape {
		if d < -1 {
			return Tensor[T]{}, fmt.Errorf("tensor: negative dimension %d at axis %d", d, i)
		}
		if d == -1 {
			if inferAxis != -1 {
				return Tensor[T]{}, fmt.Errorf("tensor: multiple -1 dimensions in shape %s", newShape.String())
			}
			inferAxis = i
			continue
		}
		if d == 0 {
			hasZero = true
			continue
		}
		if !hasZero {
			if knownProd > math.MaxInt/int(d) {
				return Tensor[T]{}, fmt.Errorf("tensor: element count overflow on axis %d", i)
			}
			knownProd *= int(d)
		}
	}

	if inferAxis >= 0 {
		if hasZero {
			return Tensor[T]{}, fmt.Errorf("tensor: cannot infer -1 dimension in zero-sized shape %s", newShape.String())
		}
		if len(t.Data)%knownProd != 0 {
			return Tensor[T]{}, fmt.Errorf("tensor: data length %d is not divisible by known product %d for shape %s", len(t.Data), knownProd, newShape.String())
		}
		inferred := len(t.Data) / knownProd
		if inferred > math.MaxInt32 {
			return Tensor[T]{}, fmt.Errorf("tensor: inferred dimension %d overflows int32", inferred)
		}
		newShape[inferAxis] = int32(inferred)
	} else if err := newShape.ValidateLen(len(t.Data)); err != nil {
		return Tensor[T]{}, err
	}

	n := len(t.Data)
	return Tensor[T]{
		Data:  t.Data[:n:n],
		Shape: newShape,
	}, nil
}

func (t Tensor[T]) leadingStride() (int, int, error) {
	if len(t.Shape) == 0 {
		return 0, 0, fmt.Errorf("tensor: cannot slice scalar tensor")
	}
	d0 := t.Shape[0]
	if d0 < 0 {
		return 0, 0, fmt.Errorf("tensor: negative dimension %d at axis 0", d0)
	}
	stride, err := t.Shape[1:].NumElements()
	if err != nil {
		return 0, 0, err
	}
	return int(d0), stride, nil
}

// Slice returns a zero-copy sub-tensor along axis 0 without heap allocations.
// For a 1D tensor of shape [N], Slice returns a rank-0 scalar tensor.
func (t Tensor[T]) Slice(index int) (Tensor[T], error) {
	d0, stride, err := t.leadingStride()
	if err != nil {
		return Tensor[T]{}, err
	}
	if index < 0 || index >= d0 {
		return Tensor[T]{}, fmt.Errorf("tensor: slice index %d out of range [0, %d)", index, d0)
	}
	if stride > 0 && index > (math.MaxInt-stride)/stride {
		return Tensor[T]{}, fmt.Errorf("tensor: slice offset overflows int for index %d and stride %d", index, stride)
	}
	start := index * stride
	end := start + stride
	if end > len(t.Data) {
		return Tensor[T]{}, fmt.Errorf("tensor: slice range [%d:%d] exceeds data length %d", start, end, len(t.Data))
	}
	subShape := t.Shape[1:len(t.Shape):len(t.Shape)]
	return Tensor[T]{
		Data:  t.Data[start:end:end],
		Shape: subShape,
	}, nil
}

// SliceRange returns a zero-copy sub-tensor covering indices [start, end) along axis 0.
func (t Tensor[T]) SliceRange(start, end int) (Tensor[T], error) {
	d0, stride, err := t.leadingStride()
	if err != nil {
		return Tensor[T]{}, err
	}
	if start < 0 || end < start || end > d0 {
		return Tensor[T]{}, fmt.Errorf("tensor: slice range [%d:%d] out of range [0, %d]", start, end, d0)
	}
	if stride > 0 && end > math.MaxInt/stride {
		return Tensor[T]{}, fmt.Errorf("tensor: slice range [%d:%d] overflows int for stride %d", start, end, stride)
	}
	dataStart := start * stride
	dataEnd := end * stride
	if dataEnd > len(t.Data) {
		return Tensor[T]{}, fmt.Errorf("tensor: slice range [%d:%d] exceeds data length %d", dataStart, dataEnd, len(t.Data))
	}
	newShape := t.Shape.Clone()
	newShape[0] = int32(end - start)
	return Tensor[T]{
		Data:  t.Data[dataStart:dataEnd:dataEnd],
		Shape: newShape,
	}, nil
}

// Clone returns an independent deep copy of t's Data and Shape.
func (t Tensor[T]) Clone() Tensor[T] {
	return Tensor[T]{
		Data:  slices.Clone(t.Data),
		Shape: t.Shape.Clone(),
	}
}

// String formats a concise summary of element type and shape.
func (t Tensor[T]) String() string {
	var zero T
	return fmt.Sprintf("Tensor[%T]%s", zero, t.Shape.String())
}
