//go:build !windows

package litert

import (
	"context"
	"fmt"
	"math"
	"runtime"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// OpenModelFromFD loads a .tflite model slice [offset, offset+size) from POSIX
// file descriptor fd. LiteRT duplicates fd internally; callers retain ownership
// of fd and may close it after OpenModelFromFD returns.
func OpenModelFromFD(env *Environment, fd int, offset, size uint64) (*Model, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if fd < 0 || fd > math.MaxInt32 {
		return nil, &Error{
			Op:       "OpenModelFromFD",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("invalid file descriptor %d", fd),
		}
	}
	if size == 0 {
		return nil, &Error{
			Op:       "OpenModelFromFD",
			Sentinel: ErrInvalidArgument,
			Msg:      "size must be positive",
		}
	}
	if offset > math.MaxUint64-size {
		return nil, &Error{
			Op:       "OpenModelFromFD",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("offset %d + size %d overflows uint64", offset, size),
		}
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	cFD := int32(fd)
	off := offset
	sz := size
	var handle uintptr

	st, callErr := env.syms.CreateModelFromFd.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &cFD),
		capi.Ptr(&pin, &off),
		capi.Ptr(&pin, &sz),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateModelFromFd", st, callErr); err != nil {
		return nil, err
	}
	m := &Model{syms: env.syms, handle: handle}
	trackHandle(m)
	return m, nil
}

// OpenFD loads a .tflite model region [offset, offset+size) from POSIX file
// descriptor fd, compiles it with opts, and returns an owning Engine.
func OpenFD(ctx context.Context, fd int, offset, size uint64, opts ...OpenOption) (*Engine, error) {
	return openEngine(ctx, func(env *Environment) (*Model, error) {
		return OpenModelFromFD(env, fd, offset, size)
	}, opts...)
}
