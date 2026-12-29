//go:build !windows

package litert

import (
	"fmt"
	"math"
	"runtime"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// NewEventFromSyncFenceFD creates a caller-owned Event from a POSIX sync fence
// file descriptor. If ownsFD is true, LiteRT closes fd when the Event is
// destroyed.
func NewEventFromSyncFenceFD(env *Environment, fd int, ownsFD bool) (*Event, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if fd < 0 || fd > math.MaxInt32 {
		return nil, &Error{
			Op:       "NewEventFromSyncFenceFD",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("invalid sync fence fd %d", fd),
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	cFD := int32(fd)
	var owns byte
	if ownsFD {
		owns = 1
	}
	var handle uintptr
	st, callErr := env.syms.CreateEventFromSyncFenceFd.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &cFD),
		capi.Ptr(&pin, &owns),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateEventFromSyncFenceFd", st, callErr); err != nil {
		return nil, err
	}
	return newOwnedEvent(env.syms, handle), nil
}

// SyncFenceFD returns the event's underlying sync fence file descriptor.
func (e *Event) SyncFenceFD() (int, error) {
	if !e.valid() {
		return -1, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var fd int32
	st, callErr := e.syms.GetEventSyncFenceFd.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &fd))
	if err := statusErr("LiteRtGetEventSyncFenceFd", st, callErr); err != nil {
		return -1, err
	}
	return int(fd), nil
}

// DupFD returns a duplicated copy of the event's sync fence file descriptor.
// Callers own the returned descriptor and must close it when finished.
func (e *Event) DupFD() (int, error) {
	if !e.valid() {
		return -1, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var fd int32
	st, callErr := e.syms.DupFdEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &fd))
	if err := statusErr("LiteRtDupFdEvent", st, callErr); err != nil {
		return -1, err
	}
	return int(fd), nil
}
