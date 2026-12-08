package litert

import (
	"fmt"
	"math"
	"slices"
	"sync/atomic"
	"unsafe"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// HostBuffer pairs a 64-byte-aligned Go-owned TensorBuffer with a typed Go
// slice view pointing directly to the pinned backing memory.
type HostBuffer[T Element] struct {
	buf    *TensorBuffer
	data   []T
	shape  tensor.Shape
	closed atomic.Bool
}

// AllocHostBuffer allocates 64-byte-aligned backing memory for shape dims and
// wraps it in a zero-copy host-memory TensorBuffer of element type T.
func AllocHostBuffer[T Element](dims ...int32) (*HostBuffer[T], error) {
	shape := tensor.Shape(slices.Clone(dims))
	n, err := shape.NumElements()
	if err != nil {
		return nil, &Error{Op: "AllocHostBuffer", Sentinel: ErrInvalidArgument, Cause: err}
	}
	if n == 0 {
		return nil, &Error{Op: "AllocHostBuffer", Sentinel: ErrInvalidArgument, Msg: "cannot allocate zero-element host buffer"}
	}
	var zero T
	elemSize := int(unsafe.Sizeof(zero))
	if elemSize <= 0 || n > math.MaxInt/elemSize {
		return nil, &Error{
			Op:       "AllocHostBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("host buffer size overflow for shape %s", shape.String()),
		}
	}
	raw := AllocAlignedBytes(n * elemSize)
	if len(raw) == 0 {
		return nil, &Error{Op: "AllocHostBuffer", Sentinel: ErrInvalidArgument, Msg: "empty host allocation"}
	}
	tt := TensorType{
		ElementType: elementTypeOf[T](),
		Shape:       shape,
	}
	buf, err := NewHostBuffer(tt, raw)
	if err != nil {
		return nil, err
	}
	data := unsafe.Slice((*T)(unsafe.Pointer(&raw[0])), n)[:n:n]
	return &HostBuffer[T]{
		buf:   buf,
		data:  data,
		shape: shape,
	}, nil
}

func (h *HostBuffer[T]) valid() bool {
	return h != nil && !h.closed.Load() && h.buf.valid()
}

// Buffer returns the underlying *TensorBuffer, or nil if h is nil or closed.
func (h *HostBuffer[T]) Buffer() *TensorBuffer {
	if !h.valid() {
		return nil
	}
	return h.buf
}

// Data returns the zero-copy typed host slice, valid until Close is called.
func (h *HostBuffer[T]) Data() []T {
	if !h.valid() {
		return nil
	}
	return h.data
}

// Shape returns a copy of the host buffer's tensor shape.
func (h *HostBuffer[T]) Shape() tensor.Shape {
	if h == nil {
		return nil
	}
	return h.shape.Clone()
}

// Tensor returns a zero-copy shaped Tensor[T] aliasing h.Data().
func (h *HostBuffer[T]) Tensor() tensor.Tensor[T] {
	if !h.valid() {
		return tensor.Tensor[T]{}
	}
	return tensor.Tensor[T]{
		Data:  h.data,
		Shape: h.shape.Clone(),
	}
}

// Close destroys the underlying TensorBuffer and unpins the backing slice.
func (h *HostBuffer[T]) Close() error {
	if h == nil || h.closed.Swap(true) {
		return nil
	}
	buf := h.buf
	h.buf = nil
	h.data = nil
	if buf == nil {
		return nil
	}
	return buf.Close()
}
