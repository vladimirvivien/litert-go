package litert

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// EventType identifies a LiteRtEvent synchronization primitive kind.
type EventType int32

const (
	EventTypeUnknown            EventType = 0
	EventTypeSyncFenceFD        EventType = 1
	EventTypeOpenCL             EventType = 2
	EventTypeEGLSyncFence       EventType = 3
	EventTypeEGLNativeSyncFence EventType = 4
	EventTypeCustom             EventType = 5
)

// String returns a concise name for the event type.
func (t EventType) String() string {
	switch t {
	case EventTypeUnknown:
		return "unknown"
	case EventTypeSyncFenceFD:
		return "sync_fence_fd"
	case EventTypeOpenCL:
		return "opencl"
	case EventTypeEGLSyncFence:
		return "egl_sync_fence"
	case EventTypeEGLNativeSyncFence:
		return "egl_native_sync_fence"
	case EventTypeCustom:
		return "custom"
	default:
		return fmt.Sprintf("EventType(%d)", int32(t))
	}
}

// Event wraps a LiteRtEvent synchronization primitive, either caller-owned
// (created via NewManagedEvent or NewEventFrom*) or borrowed from a TensorBuffer.
type Event struct {
	syms     *capi.Symbols
	handle   uintptr
	buf      *TensorBuffer
	eventGen uint64
	owned    atomic.Bool
	closed   atomic.Bool
	mu       sync.Mutex
}

func newOwnedEvent(syms *capi.Symbols, handle uintptr) *Event {
	ev := &Event{syms: syms, handle: handle}
	ev.owned.Store(true)
	trackHandle(ev)
	return ev
}

// NewManagedEvent creates a caller-owned LiteRtEvent of the specified type.
// Call Close when finished unless ownership is transferred via TensorBuffer.SetEvent.
func NewManagedEvent(env *Environment, typ EventType) (*Event, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if typ <= EventTypeUnknown || typ > EventTypeCustom {
		return nil, &Error{
			Op:       "NewManagedEvent",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("invalid event type %d", int32(typ)),
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	t := int32(typ)
	var handle uintptr
	st, callErr := env.syms.CreateManagedEvent.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &t),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateManagedEvent", st, callErr); err != nil {
		return nil, err
	}
	return newOwnedEvent(env.syms, handle), nil
}

// NewEventFromOpenCL wraps an existing cl_event handle in a caller-owned Event.
// Closing the Event does not release the underlying cl_event.
func NewEventFromOpenCL(env *Environment, clEvent uintptr) (*Event, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if clEvent == 0 {
		return nil, &Error{
			Op:       "NewEventFromOpenCL",
			Sentinel: ErrInvalidArgument,
			Msg:      "cl_event handle must be non-zero",
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	cl := clEvent
	var handle uintptr
	st, callErr := env.syms.CreateEventFromOpenClEvent.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &cl),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateEventFromOpenClEvent", st, callErr); err != nil {
		return nil, err
	}
	return newOwnedEvent(env.syms, handle), nil
}

// NewEventFromEGLSync wraps an existing EGLSyncKHR handle in a caller-owned Event.
func NewEventFromEGLSync(env *Environment, eglSync uintptr) (*Event, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if eglSync == 0 {
		return nil, &Error{
			Op:       "NewEventFromEGLSync",
			Sentinel: ErrInvalidArgument,
			Msg:      "egl_sync handle must be non-zero",
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	syncH := eglSync
	var handle uintptr
	st, callErr := env.syms.CreateEventFromEglSyncFence.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &syncH),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateEventFromEglSyncFence", st, callErr); err != nil {
		return nil, err
	}
	return newOwnedEvent(env.syms, handle), nil
}

// Owned reports whether the caller currently owns e (and therefore whether Close
// will destroy the underlying native LiteRtEvent).
func (e *Event) Owned() bool {
	return e != nil && e.owned.Load() && !e.closed.Load()
}

func (e *Event) valid() bool {
	if e == nil || e.handle == 0 || e.syms == nil || e.closed.Load() {
		return false
	}
	if e.buf != nil && (!e.buf.valid() || e.buf.eventGen.Load() != e.eventGen) {
		return false
	}
	return true
}

// Close destroys a caller-owned Event. It is a safe no-op for nil, already
// closed, or borrowed TensorBuffer-owned events (including events whose
// ownership was transferred via TensorBuffer.SetEvent).
func (e *Event) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if !e.owned.Load() || e.closed.Swap(true) {
		e.mu.Unlock()
		return nil
	}
	e.owned.Store(false)
	h := e.handle
	syms := e.syms
	e.mu.Unlock()

	untrackHandle(e)
	if h == 0 || syms == nil {
		return nil
	}
	var pin runtime.Pinner
	hh := h
	err := statusErr("LiteRtDestroyEvent", 0, syms.DestroyEvent.CallVoid(capi.Ptr(&pin, &hh)))
	pin.Unpin()
	return err
}

// Wait blocks until the event signals or timeout elapses (< 0 waits forever).
func (e *Event) Wait(timeout time.Duration) error {
	if !e.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	ms := int64(-1)
	if timeout >= 0 {
		ms = timeout.Milliseconds()
		if timeout > 0 && ms == 0 {
			ms = 1
		}
	}
	st, callErr := e.syms.WaitEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Ptr(&pin, &ms))
	return statusErr("LiteRtWaitEvent", st, callErr)
}

// Signal signals the event to notify waiters.
func (e *Event) Signal() error {
	if !e.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	st, callErr := e.syms.SignalEvent.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr("LiteRtSignalEvent", st, callErr)
}

// IsSignaled reports whether the event has already signaled.
func (e *Event) IsSignaled() (bool, error) {
	if !e.valid() {
		return false, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var sig byte
	st, callErr := e.syms.IsEventSignaled.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &sig))
	if err := statusErr("LiteRtIsEventSignaled", st, callErr); err != nil {
		return false, err
	}
	return sig != 0, nil
}

// Type returns the synchronization primitive type of the event.
func (e *Event) Type() (EventType, error) {
	if !e.valid() {
		return EventTypeUnknown, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var t int32
	st, callErr := e.syms.GetEventEventType.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &t))
	if err := statusErr("LiteRtGetEventEventType", st, callErr); err != nil {
		return EventTypeUnknown, err
	}
	return EventType(t), nil
}

// OpenCLEvent returns the underlying cl_event handle if supported by the event.
func (e *Event) OpenCLEvent() (uintptr, error) {
	if !e.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var out uintptr
	st, callErr := e.syms.GetEventOpenClEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr("LiteRtGetEventOpenClEvent", st, callErr); err != nil {
		return 0, err
	}
	return out, nil
}

// EGLSync returns the underlying EGLSyncKHR handle if supported by the event.
func (e *Event) EGLSync() (uintptr, error) {
	if !e.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var out uintptr
	st, callErr := e.syms.GetEventEglSync.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr("LiteRtGetEventEglSync", st, callErr); err != nil {
		return 0, err
	}
	return out, nil
}

// CustomNativeEvent returns the native pointer of a custom event if supported.
func (e *Event) CustomNativeEvent() (uintptr, error) {
	if !e.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var out uintptr
	st, callErr := e.syms.GetEventCustomNativeEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr("LiteRtGetEventCustomNativeEvent", st, callErr); err != nil {
		return 0, err
	}
	return out, nil
}

// SetEvent attaches a caller-owned Event to b. On success, ownership transfers
// to b: subsequent calls to ev.Close() are safe no-ops, and ev remains usable
// as a borrowed view until b.ClearEvent() or b.Close() is called.
func (b *TensorBuffer) SetEvent(ev *Event) error {
	if !b.valid() {
		return ErrClosed
	}
	if ev == nil {
		return &Error{Op: "TensorBuffer.SetEvent", Sentinel: ErrInvalidArgument, Msg: "event must not be nil"}
	}
	ev.mu.Lock()
	defer ev.mu.Unlock()

	if !ev.valid() {
		return ErrClosed
	}
	if !ev.owned.Load() {
		return &Error{
			Op:       "TensorBuffer.SetEvent",
			Sentinel: ErrInvalidArgument,
			Msg:      "event is not caller-owned",
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	bh := b.handle
	eh := ev.handle
	st, callErr := b.syms.SetTensorBufferEvent.CallStatus(
		&pin,
		capi.Ptr(&pin, &bh),
		capi.Ptr(&pin, &eh),
	)
	if err := statusErr("LiteRtSetTensorBufferEvent", st, callErr); err != nil {
		return err
	}
	ev.owned.Store(false)
	untrackHandle(ev)
	ev.buf = b
	ev.eventGen = b.eventGen.Add(1)
	return nil
}
