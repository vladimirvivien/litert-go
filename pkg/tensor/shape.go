// Package tensor provides standard-library tensor types, shape and stride
// descriptors, IEEE-754 Float16/BFloat16 half-precision scalars, affine
// quantization/dequantization, and common postprocessing operations (Softmax,
// TopK, L2 normalization, cosine similarity, IoU, and NMS).
package tensor

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Shape represents tensor axis dimensions in row-major order.
// Negative dimensions (typically -1) denote unknown dynamic dimensions.
type Shape []int32

// HasShape is implemented by shaped tensors, shape descriptors, and model tensor specs.
type HasShape interface {
	TensorShape() Shape
}

// TensorShape implements HasShape.
func (s Shape) TensorShape() Shape { return s }

// Rank returns the number of dimensions (0 for a scalar shape).
func (s Shape) Rank() int { return len(s) }

// IsScalar reports whether s has rank 0.
func (s Shape) IsScalar() bool { return len(s) == 0 }

// IsDynamic reports whether any axis in s has size < 0.
func (s Shape) IsDynamic() bool {
	for _, d := range s {
		if d < 0 {
			return true
		}
	}
	return false
}

// Clone returns an independent copy of s.
func (s Shape) Clone() Shape {
	return slices.Clone(s)
}

// Dim returns the size of axis. Negative axes index from the end (for example,
// axis -1 returns the final dimension size).
func (s Shape) Dim(axis int) (int32, error) {
	orig := axis
	if axis < 0 {
		axis += len(s)
	}
	if axis < 0 || axis >= len(s) {
		return 0, fmt.Errorf("tensor: axis %d out of range for rank %d", orig, len(s))
	}
	return s[axis], nil
}

// NumElements returns the total scalar element count for a non-negative shape.
// An empty shape (scalar tensor) has 1 element.
func (s Shape) NumElements() (int, error) {
	hasZero := false
	for i, d := range s {
		if d < 0 {
			return 0, fmt.Errorf("tensor: negative dimension %d at axis %d", d, i)
		}
		if d == 0 {
			hasZero = true
		}
	}
	if hasZero {
		return 0, nil
	}
	n := 1
	for i, d := range s {
		if n > math.MaxInt/int(d) {
			return 0, fmt.Errorf("tensor: element count overflow on axis %d", i)
		}
		n *= int(d)
	}
	return n, nil
}

// Strides computes row-major element strides for a non-negative shape.
func (s Shape) Strides() ([]int, error) {
	if _, err := s.NumElements(); err != nil {
		return nil, err
	}
	if len(s) == 0 {
		return []int{}, nil
	}
	strides := make([]int, len(s))
	acc := 1
	for i := len(s) - 1; i >= 0; i-- {
		strides[i] = acc
		if i > 0 {
			d := int(s[i])
			if d > 0 {
				if acc > math.MaxInt/d {
					return nil, fmt.Errorf("tensor: stride overflow on axis %d", i)
				}
				acc *= d
			}
		}
	}
	return strides, nil
}

// ValidateLen verifies that n matches the total element count of s.
func (s Shape) ValidateLen(n int) error {
	if n < 0 {
		return fmt.Errorf("tensor: negative length %d", n)
	}
	want, err := s.NumElements()
	if err != nil {
		return err
	}
	if n != want {
		return fmt.Errorf("tensor: length %d does not match shape %s (%d elements)", n, s.String(), want)
	}
	return nil
}

// Offset computes the row-major flat element offset for indices with zero heap
// allocations on valid inputs.
func (s Shape) Offset(indices ...int) (int, error) {
	if len(indices) != len(s) {
		return 0, fmt.Errorf("tensor: expected %d indices for shape %s, got %d", len(s), s.String(), len(indices))
	}
	off := 0
	for i, d := range s {
		if d < 0 {
			return 0, fmt.Errorf("tensor: negative dimension %d at axis %d", d, i)
		}
		idx := indices[i]
		if idx < 0 || idx >= int(d) {
			return 0, fmt.Errorf("tensor: index %d out of range [0, %d) at axis %d", idx, d, i)
		}
		if off > (math.MaxInt-idx)/int(d) {
			return 0, fmt.Errorf("tensor: offset overflow on axis %d", i)
		}
		off = off*int(d) + idx
	}
	return off, nil
}

// Equal reports whether s and other have identical rank and axis sizes.
func (s Shape) Equal(other Shape) bool {
	return slices.Equal(s, other)
}

// Match verifies that s has len(expected) axes and that each non-negative
// expected[i] matches s[i]. Negative expected values (for example -1) match
// any dimension size as wildcards.
func (s Shape) Match(expected ...int32) error {
	if len(s) != len(expected) {
		return fmt.Errorf("tensor: shape %s rank %d does not match expected %s", s.String(), len(s), Shape(expected).String())
	}
	for i, want := range expected {
		if want >= 0 && s[i] != want {
			return fmt.Errorf("tensor: shape %s mismatch at axis %d: got %d, want %d", s.String(), i, s[i], want)
		}
	}
	return nil
}

// String formats s compactly, rendering dynamic dimensions (< 0) as "?".
func (s Shape) String() string {
	if len(s) == 0 {
		return "[]"
	}
	var b strings.Builder
	b.Grow(len(s)*4 + 2)
	b.WriteByte('[')
	for i, d := range s {
		if i > 0 {
			b.WriteString(", ")
		}
		if d < 0 {
			b.WriteByte('?')
		} else {
			b.WriteString(strconv.FormatInt(int64(d), 10))
		}
	}
	b.WriteByte(']')
	return b.String()
}

// CheckDims validates v's Shape against expected dimensions (-1 matches any size).
func CheckDims(v HasShape, expected ...int32) error {
	if v == nil {
		return fmt.Errorf("tensor: nil HasShape")
	}
	return v.TensorShape().Match(expected...)
}
