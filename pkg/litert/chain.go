package litert

import "fmt"

// CopyBuffer waits on any pending event attached to src and copies src's
// packed bytes directly into dst via locked views without allocating an
// intermediate Go slice. Both buffers must be open and have compatible packed
// byte sizes (src packed size <= dst packed size).
func CopyBuffer(dst, src *TensorBuffer) error {
	if !dst.valid() || !src.valid() {
		return ErrClosed
	}
	if err := src.Wait(-1); err != nil {
		return err
	}
	srcSize, err := src.PackedSize()
	if err != nil {
		return err
	}
	dstSize, err := dst.PackedSize()
	if err != nil {
		return err
	}
	if srcSize > dstSize {
		return &Error{
			Op:       "CopyBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("source packed size %d exceeds destination packed size %d", srcSize, dstSize),
		}
	}
	return src.ViewBytesRead(func(srcBytes []byte) error {
		return dst.ViewBytesWrite(func(dstBytes []byte) error {
			copy(dstBytes, srcBytes)
			return nil
		})
	})
}

// CloneTo allocates a new managed TensorBuffer of target storage type in env
// matching b's TensorType and packed size, copies b's contents into it via
// CopyBuffer, and returns the caller-owned destination buffer.
func (b *TensorBuffer) CloneTo(env *Environment, target BufferType) (*TensorBuffer, error) {
	if !b.valid() || !env.valid() {
		return nil, ErrClosed
	}
	tt, err := b.TensorType()
	if err != nil {
		return nil, err
	}
	size, err := b.Size()
	if err != nil {
		return nil, err
	}
	dst, err := NewManagedBuffer(env, target, tt, size)
	if err != nil {
		return nil, err
	}
	if cErr := CopyBuffer(dst, b); cErr != nil {
		_ = dst.Close()
		return nil, cErr
	}
	return dst, nil
}
