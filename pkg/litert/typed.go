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

// WriteSlice copies src into buf after validating that T matches the buffer's
// element type and fits within the packed buffer size.
func WriteSlice[T Element](buf *TensorBuffer, src []T) error {
	if !buf.valid() {
		return ErrClosed
	}
	if len(src) == 0 {
		return nil
	}
	packed, _, err := checkSliceBuffer[T]("WriteSlice", buf)
	if err != nil {
		return err
	}
	byteLen := uint64(len(src)) * uint64(unsafe.Sizeof(src[0]))
	if byteLen > packed {
		return &Error{
			Op:       "WriteSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input byte length %d exceeds buffer packed size %d", byteLen, packed),
		}
	}
	addr, err := buf.Lock(LockWrite)
	if err != nil {
		return err
	}
	n := int(byteLen)
	copy(unsafe.Slice((*byte)(addr), n), unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), n))
	return buf.Unlock()
}

// ReadSliceInto copies the packed contents of buf into dst after validating
// that T matches the buffer's element type and fits within dst.
func ReadSliceInto[T Element](buf *TensorBuffer, dst []T) error {
	if !buf.valid() {
		return ErrClosed
	}
	if len(dst) == 0 {
		return nil
	}
	packed, _, err := checkSliceBuffer[T]("ReadSliceInto", buf)
	if err != nil {
		return err
	}
	byteLen := uint64(len(dst)) * uint64(unsafe.Sizeof(dst[0]))
	if byteLen > packed {
		return &Error{
			Op:       "ReadSliceInto",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("destination byte length %d exceeds buffer packed size %d", byteLen, packed),
		}
	}
	addr, err := buf.Lock(LockRead)
	if err != nil {
		return err
	}
	n := int(byteLen)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), n), unsafe.Slice((*byte)(addr), n))
	return buf.Unlock()
}

// ReadSlice reads all packed elements from buf into a newly allocated typed Go slice.
func ReadSlice[T Element](buf *TensorBuffer) ([]T, error) {
	packed, _, err := checkSliceBuffer[T]("ReadSlice", buf)
	if err != nil {
		return nil, err
	}
	var zero T
	elemSize := uint64(unsafe.Sizeof(zero))
	if elemSize == 0 || packed%elemSize != 0 {
		return nil, &Error{
			Op:       "ReadSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("packed size %d is not a multiple of element size %d", packed, elemSize),
		}
	}
	countU64 := packed / elemSize
	if countU64 > math.MaxInt {
		return nil, &Error{
			Op:       "ReadSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("element count %d overflows int", countU64),
		}
	}
	count := int(countU64)
	dst := make([]T, count)
	if count == 0 {
		return dst, nil
	}
	addr, err := buf.Lock(LockRead)
	if err != nil {
		return nil, err
	}
	n := int(packed)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), n), unsafe.Slice((*byte)(addr), n))
	if uErr := buf.Unlock(); uErr != nil {
		return nil, uErr
	}
	return dst, nil
}

// ViewRead maps buf read-only and invokes fn with a capacity-clamped typed slice
// pointing directly into mapped native memory. The buffer is unlocked via defer
// before ViewRead returns; callers must not retain data after fn returns.
func ViewRead[T Element](buf *TensorBuffer, fn func(data []T) error) error {
	return viewSlice("ViewRead", LockRead, buf, fn)
}

// ViewWrite maps buf for writing and invokes fn with a capacity-clamped typed slice
// pointing directly into mapped native memory. The buffer is unlocked via defer
// before ViewWrite returns; callers must not retain dst after fn returns.
func ViewWrite[T Element](buf *TensorBuffer, fn func(dst []T) error) error {
	return viewSlice("ViewWrite", LockWrite, buf, fn)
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

// WriteTensor validates src's element type, shape, and length against buf and
// writes src.Data into buf.
func WriteTensor[T Element](buf *TensorBuffer, src tensor.Tensor[T]) error {
	if !buf.valid() {
		return ErrClosed
	}
	if err := src.Shape.ValidateLen(len(src.Data)); err != nil {
		return &Error{Op: "WriteTensor", Sentinel: ErrInvalidArgument, Cause: err}
	}
	if _, _, err := checkSliceBuffer[T]("WriteTensor", buf); err != nil {
		return err
	}
	if !buf.cachedType.Unranked {
		if err := buf.cachedType.Shape.Match(src.Shape...); err != nil {
			return &Error{
				Op:       "WriteTensor",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("tensor shape %s does not match buffer shape %s", src.Shape.String(), buf.cachedType.Shape.String()),
				Cause:    err,
			}
		}
	}
	return WriteSlice(buf, src.Data)
}

// ReadTensor reads all packed elements from buf and wraps them in a
// tensor.Tensor[T] carrying the buffer's ranked shape.
func ReadTensor[T Element](buf *TensorBuffer) (tensor.Tensor[T], error) {
	data, err := ReadSlice[T](buf)
	if err != nil {
		return tensor.Tensor[T]{}, err
	}
	ten, tErr := tensor.New(data, buf.cachedType.Shape...)
	if tErr != nil {
		return tensor.Tensor[T]{}, &Error{Op: "ReadTensor", Sentinel: ErrInvalidArgument, Cause: tErr}
	}
	return ten, nil
}
