//go:build windows

package litert

import "context"

// OpenModelFromFD is unsupported on Windows because LiteRtCreateModelFromFd
// expects a POSIX file descriptor. Use OpenModelFromFile or OpenModelFromBuffer.
func OpenModelFromFD(_ *Environment, _ int, _, _ uint64) (*Model, error) {
	return nil, &Error{
		Op:       "OpenModelFromFD",
		Sentinel: ErrUnsupported,
		Msg:      "POSIX file descriptors are not supported on Windows; use Open or OpenBytes",
	}
}

// OpenFD is unsupported on Windows because LiteRtCreateModelFromFd expects a
// POSIX file descriptor. Use Open or OpenBytes.
func OpenFD(_ context.Context, _ int, _, _ uint64, _ ...OpenOption) (*Engine, error) {
	return nil, &Error{
		Op:       "OpenFD",
		Sentinel: ErrUnsupported,
		Msg:      "POSIX file descriptors are not supported on Windows; use Open or OpenBytes",
	}
}
