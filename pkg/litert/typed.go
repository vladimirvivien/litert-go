package litert

import (
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// Element constrains fixed-width scalar element types that support typed
// TensorBuffer slice I/O, zero-copy views, and HostBuffer allocation.
type Element = tensor.Scalar

func elementTypeOf[T Element]() ElementType {
	switch any((*T)(nil)).(type) {
	case *float32:
		return ElementFloat32
	case *float64:
		return ElementFloat64
	case *tensor.Float16:
		return ElementFloat16
	case *tensor.BFloat16:
		return ElementBFloat16
	case *int8:
		return ElementInt8
	case *uint8:
		return ElementUInt8
	case *int16:
		return ElementInt16
	case *uint16:
		return ElementUInt16
	case *int32:
		return ElementInt32
	case *uint32:
		return ElementUInt32
	case *int64:
		return ElementInt64
	case *uint64:
		return ElementUInt64
	case *bool:
		return ElementBool
	default:
		return ElementNone
	}
}

func checkSliceBuffer[T Element](op string, buf *TensorBuffer) (uint64, ElementType, error) {
	if !buf.valid() {
		return 0, ElementNone, ErrClosed
	}
	if err := buf.ensureMeta(); err != nil {
		return 0, ElementNone, err
	}
	want := elementTypeOf[T]()
	if buf.cachedType.ElementType != want {
		return 0, want, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("tensor element type %s does not match Go slice element type %s", buf.cachedType.ElementType, want),
		}
	}
	return buf.packedSize, want, nil
}

// WriteSlice copies src into b after validating that T matches the buffer's
// element type and fits within the packed buffer size.
func (b *TensorBuffer) WriteSlice[T Element](src []T) error {
	if !b.valid() {
		return ErrClosed
	}
	if len(src) == 0 {
		return nil
	}
	packed, _, err := checkSliceBuffer[T]("TensorBuffer.WriteSlice", b)
	if err != nil {
		return err
	}
	byteLen := uint64(len(src)) * uint64(unsafe.Sizeof(src[0]))
	if byteLen > packed {
		return &Error{
			Op:       "TensorBuffer.WriteSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input byte length %d exceeds buffer packed size %d", byteLen, packed),
		}
	}
	addr, err := b.Lock(LockWrite)
	if err != nil {
		return err
	}
	n := int(byteLen)
	copy(unsafe.Slice((*byte)(addr), n), unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), n))
	return b.Unlock()
}

// ReadSliceInto copies the packed contents of b into dst after validating
// that T matches the buffer's element type and fits within dst.
func (b *TensorBuffer) ReadSliceInto[T Element](dst []T) error {
	if !b.valid() {
		return ErrClosed
	}
	if len(dst) == 0 {
		return nil
	}
	packed, _, err := checkSliceBuffer[T]("TensorBuffer.ReadSliceInto", b)
	if err != nil {
		return err
	}
	byteLen := uint64(len(dst)) * uint64(unsafe.Sizeof(dst[0]))
	if byteLen > packed {
		return &Error{
			Op:       "TensorBuffer.ReadSliceInto",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("destination byte length %d exceeds buffer packed size %d", byteLen, packed),
		}
	}
	addr, err := b.Lock(LockRead)
	if err != nil {
		return err
	}
	n := int(byteLen)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), n), unsafe.Slice((*byte)(addr), n))
	return b.Unlock()
}

// ReadSlice reads all packed elements from b into a newly allocated typed Go slice.
func (b *TensorBuffer) ReadSlice[T Element]() ([]T, error) {
	packed, _, err := checkSliceBuffer[T]("TensorBuffer.ReadSlice", b)
	if err != nil {
		return nil, err
	}
	var zero T
	elemSize := uint64(unsafe.Sizeof(zero))
	if elemSize == 0 || packed%elemSize != 0 {
		return nil, &Error{
			Op:       "TensorBuffer.ReadSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("packed size %d is not a multiple of element size %d", packed, elemSize),
		}
	}
	countU64 := packed / elemSize
	if countU64 > math.MaxInt {
		return nil, &Error{
			Op:       "TensorBuffer.ReadSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("element count %d overflows int", countU64),
		}
	}
	count := int(countU64)
	dst := make([]T, count)
	if count == 0 {
		return dst, nil
	}
	addr, err := b.Lock(LockRead)
	if err != nil {
		return nil, err
	}
	n := int(packed)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), n), unsafe.Slice((*byte)(addr), n))
	if uErr := b.Unlock(); uErr != nil {
		return nil, uErr
	}
	return dst, nil
}

// ViewRead maps b read-only and invokes fn with a capacity-clamped typed slice
// pointing directly into mapped native memory. The buffer is unlocked via defer
// before ViewRead returns; callers must not retain data after fn returns.
func (b *TensorBuffer) ViewRead[T Element](fn func(data []T) error) error {
	return viewSlice("TensorBuffer.ViewRead", LockRead, b, fn)
}

// ViewWrite maps b for writing and invokes fn with a capacity-clamped typed slice
// pointing directly into mapped native memory. The buffer is unlocked via defer
// before ViewWrite returns; callers must not retain dst after fn returns.
func (b *TensorBuffer) ViewWrite[T Element](fn func(dst []T) error) error {
	return viewSlice("TensorBuffer.ViewWrite", LockWrite, b, fn)
}

func viewSlice[T Element](op string, mode LockMode, buf *TensorBuffer, fn func([]T) error) (err error) {
	if fn == nil {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "nil view callback"}
	}
	packed, _, err := checkSliceBuffer[T](op, buf)
	if err != nil {
		return err
	}
	var zero T
	elemSize := uint64(unsafe.Sizeof(zero))
	if elemSize == 0 || packed%elemSize != 0 {
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("packed size %d is not a multiple of element size %d", packed, elemSize),
		}
	}
	countU64 := packed / elemSize
	if countU64 == 0 {
		return fn(nil)
	}
	if countU64 > math.MaxInt {
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("element count %d overflows int", countU64),
		}
	}
	addr, lockErr := buf.Lock(mode)
	if lockErr != nil {
		return lockErr
	}
	defer func() {
		if uErr := buf.Unlock(); uErr != nil {
			err = errors.Join(err, uErr)
		}
	}()
	count := int(countU64)
	return fn(unsafe.Slice((*T)(addr), count)[:count:count])
}

// WriteTensor validates src's element type, shape, and length against b and
// writes src.Data into b.
func (b *TensorBuffer) WriteTensor[T Element](src tensor.Tensor[T]) error {
	if !b.valid() {
		return ErrClosed
	}
	if err := src.Shape.ValidateLen(len(src.Data)); err != nil {
		return &Error{Op: "TensorBuffer.WriteTensor", Sentinel: ErrInvalidArgument, Cause: err}
	}
	if _, _, err := checkSliceBuffer[T]("TensorBuffer.WriteTensor", b); err != nil {
		return err
	}
	if !b.cachedType.Unranked {
		if err := b.cachedType.Shape.Match(src.Shape...); err != nil {
			return &Error{
				Op:       "TensorBuffer.WriteTensor",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("tensor shape %s does not match buffer shape %s", src.Shape.String(), b.cachedType.Shape.String()),
				Cause:    err,
			}
		}
	}
	return b.WriteSlice(src.Data)
}

// ReadTensor reads all packed elements from b and wraps them in a
// tensor.Tensor[T] carrying the buffer's ranked shape.
func (b *TensorBuffer) ReadTensor[T Element]() (tensor.Tensor[T], error) {
	data, err := b.ReadSlice[T]()
	if err != nil {
		return tensor.Tensor[T]{}, err
	}
	ten, tErr := tensor.New(data, b.cachedType.Shape...)
	if tErr != nil {
		return tensor.Tensor[T]{}, &Error{Op: "TensorBuffer.ReadTensor", Sentinel: ErrInvalidArgument, Cause: tErr}
	}
	return ten, nil
}
