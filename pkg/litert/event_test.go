package litert

import (
	"errors"
	"runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

type fakeEventState struct {
	nextHandle uintptr
	lastType   int32
	lastFD     int32
	lastOwns   byte
	lastCL     uintptr
	lastEGL    uintptr
	signaled   bool
	waitMS     int64
	destroyed  []uintptr
	attached   map[uintptr]uintptr
	setErr     int32
	signalErr  int32
	customPtr  uintptr
}

func newFakeEventSymbols(t *testing.T, st *fakeEventState) *capi.Symbols {
	t.Helper()
	st.nextHandle = 0x100
	st.attached = make(map[uintptr]uintptr)

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cb uintptr
		switch name {
		case "LiteRtCreateManagedEvent":
			cb = purego.NewCallback(func(_ uintptr, typ int32, out unsafe.Pointer) uintptr {
				st.lastType = typ
				st.nextHandle++
				*(*uintptr)(out) = st.nextHandle
				return 0
			})
		case "LiteRtCreateEventFromSyncFenceFd":
			cb = purego.NewCallback(func(_ uintptr, fd int32, owns uint8, out unsafe.Pointer) uintptr {
				st.lastFD = fd
				st.lastOwns = owns
				st.lastType = int32(EventTypeSyncFenceFD)
				st.nextHandle++
				*(*uintptr)(out) = st.nextHandle
				return 0
			})
		case "LiteRtCreateEventFromOpenClEvent":
			cb = purego.NewCallback(func(_ uintptr, cl uintptr, out unsafe.Pointer) uintptr {
				st.lastCL = cl
				st.lastType = int32(EventTypeOpenCL)
				st.nextHandle++
				*(*uintptr)(out) = st.nextHandle
				return 0
			})
		case "LiteRtCreateEventFromEglSyncFence":
			cb = purego.NewCallback(func(_ uintptr, egl uintptr, out unsafe.Pointer) uintptr {
				st.lastEGL = egl
				st.lastType = int32(EventTypeEGLSyncFence)
				st.nextHandle++
				*(*uintptr)(out) = st.nextHandle
				return 0
			})
		case "LiteRtGetEventEventType":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*int32)(out) = st.lastType
				return 0
			})
		case "LiteRtGetEventSyncFenceFd":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*int32)(out) = st.lastFD
				return 0
			})
		case "LiteRtDupFdEvent":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*int32)(out) = st.lastFD + 10
				return 0
			})
		case "LiteRtGetEventOpenClEvent":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = st.lastCL
				return 0
			})
		case "LiteRtGetEventEglSync":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = st.lastEGL
				return 0
			})
		case "LiteRtGetEventCustomNativeEvent":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = st.customPtr
				return 0
			})
		case "LiteRtSignalEvent":
			cb = purego.NewCallback(func(_ uintptr) uintptr {
				if st.signalErr != 0 {
					return uintptr(st.signalErr)
				}
				st.signaled = true
				return 0
			})
		case "LiteRtIsEventSignaled":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				if st.signaled {
					*(*byte)(out) = 1
				} else {
					*(*byte)(out) = 0
				}
				return 0
			})
		case "LiteRtWaitEvent":
			cb = purego.NewCallback(func(_ uintptr, ms int64) uintptr {
				st.waitMS = ms
				return 0
			})
		case "LiteRtDestroyEvent":
			cb = purego.NewCallback(func(ev uintptr) uintptr {
				st.destroyed = append(st.destroyed, ev)
				return 0
			})
		case "LiteRtSetTensorBufferEvent":
			cb = purego.NewCallback(func(buf, ev uintptr) uintptr {
				if st.setErr != 0 {
					return uintptr(st.setErr)
				}
				st.attached[buf] = ev
				return 0
			})
		case "LiteRtGetTensorBufferEvent":
			cb = purego.NewCallback(func(buf uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = st.attached[buf]
				return 0
			})
		case "LiteRtClearTensorBufferEvent":
			cb = purego.NewCallback(func(buf uintptr) uintptr {
				if ev, ok := st.attached[buf]; ok {
					st.destroyed = append(st.destroyed, ev)
					delete(st.attached, buf)
				}
				return 0
			})
		default:
			return ffi.Fun{}, errors.New("unexpected symbol: " + name)
		}
		return capi.PrepAddr(name, cb, ret, args...)
	}
	return capi.NewSymbols(prep)
}

func TestEventTypeString(t *testing.T) {
	cases := map[EventType]string{
		EventTypeUnknown:            "unknown",
		EventTypeSyncFenceFD:        "sync_fence_fd",
		EventTypeOpenCL:             "opencl",
		EventTypeEGLSyncFence:       "egl_sync_fence",
		EventTypeEGLNativeSyncFence: "egl_native_sync_fence",
		EventTypeCustom:             "custom",
	}
	for typ, want := range cases {
		if got := typ.String(); got != want {
			t.Errorf("EventType(%d).String() = %q, want %q", typ, got, want)
		}
	}
	if got := EventType(42).String(); !strings.Contains(got, "42") {
		t.Errorf("EventType(42).String() = %q", got)
	}
}

func TestEventNilAndValidationGuards(t *testing.T) {
	var nilEnv *Environment
	var nilEv *Event
	var nilBuf *TensorBuffer

	if _, err := NewManagedEvent(nilEnv, EventTypeSyncFenceFD); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewManagedEvent(nilEnv) = %v, want ErrClosed", err)
	}
	if _, err := NewEventFromOpenCL(nilEnv, 1); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewEventFromOpenCL(nilEnv) = %v, want ErrClosed", err)
	}
	if _, err := NewEventFromEGLSync(nilEnv, 1); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewEventFromEGLSync(nilEnv) = %v, want ErrClosed", err)
	}
	if err := nilEv.Close(); err != nil {
		t.Fatalf("nilEv.Close() = %v, want nil", err)
	}
	if nilEv.Owned() {
		t.Fatal("nilEv.Owned() = true, want false")
	}
	if err := nilEv.Signal(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.Signal() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.Type(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.Type() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.OpenCLEvent(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.OpenCLEvent() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.EGLSync(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.EGLSync() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.CustomNativeEvent(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.CustomNativeEvent() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.SyncFenceFD(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.SyncFenceFD() = %v, want ErrClosed", err)
	}
	if _, err := nilEv.DupFD(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilEv.DupFD() = %v, want ErrClosed", err)
	}
	if err := nilBuf.SetEvent(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilBuf.SetEvent() = %v, want ErrClosed", err)
	}

	env := &Environment{syms: newFakeEventSymbols(t, &fakeEventState{}), handle: 1}
	if _, err := NewManagedEvent(env, EventTypeUnknown); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewManagedEvent(Unknown) = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewManagedEvent(env, EventType(99)); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewManagedEvent(99) = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewEventFromOpenCL(env, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewEventFromOpenCL(0) = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewEventFromEGLSync(env, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewEventFromEGLSync(0) = %v, want ErrInvalidArgument", err)
	}
}

func TestEventLifecycleAndOwnershipTransfer(t *testing.T) {
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	st := &fakeEventState{customPtr: 0xDEAD}
	syms := newFakeEventSymbols(t, st)
	env := &Environment{syms: syms, handle: 1}

	// Managed event: create, signal, inspect, wait, double-close safe.
	ev, err := NewManagedEvent(env, EventTypeCustom)
	if err != nil {
		t.Fatalf("NewManagedEvent: %v", err)
	}
	if !ev.Owned() {
		t.Fatal("managed event should be owned")
	}
	if typ, tErr := ev.Type(); tErr != nil || typ != EventTypeCustom {
		t.Fatalf("ev.Type() = (%v, %v), want (%v, nil)", typ, tErr, EventTypeCustom)
	}
	if sErr := ev.Signal(); sErr != nil {
		t.Fatalf("ev.Signal(): %v", sErr)
	}
	if sig, sErr := ev.IsSignaled(); sErr != nil || !sig {
		t.Fatalf("ev.IsSignaled() = (%v, %v), want (true, nil)", sig, sErr)
	}
	if wErr := ev.Wait(5 * time.Millisecond); wErr != nil || st.waitMS != 5 {
		t.Fatalf("ev.Wait(5ms) = %v (waitMS=%d)", wErr, st.waitMS)
	}
	if nat, nErr := ev.CustomNativeEvent(); nErr != nil || nat != 0xDEAD {
		t.Fatalf("ev.CustomNativeEvent() = (%#x, %v), want (0xDEAD, nil)", nat, nErr)
	}
	if cErr := ev.Close(); cErr != nil {
		t.Fatalf("ev.Close(): %v", cErr)
	}
	if cErr := ev.Close(); cErr != nil {
		t.Fatalf("second ev.Close(): %v", cErr)
	}
	if len(st.destroyed) != 1 {
		t.Fatalf("DestroyEvent called %d times, want 1", len(st.destroyed))
	}

	// OpenCL & EGL sync constructors and getters.
	clEv, err := NewEventFromOpenCL(env, 0xABC)
	if err != nil {
		t.Fatalf("NewEventFromOpenCL: %v", err)
	}
	if got, clErr := clEv.OpenCLEvent(); clErr != nil || got != 0xABC {
		t.Fatalf("OpenCLEvent() = (%#x, %v), want (0xABC, nil)", got, clErr)
	}
	_ = clEv.Close()

	eglEv, err := NewEventFromEGLSync(env, 0xBCD)
	if err != nil {
		t.Fatalf("NewEventFromEGLSync: %v", err)
	}
	if got, eglErr := eglEv.EGLSync(); eglErr != nil || got != 0xBCD {
		t.Fatalf("EGLSync() = (%#x, %v), want (0xBCD, nil)", got, eglErr)
	}
	_ = eglEv.Close()

	// SyncFenceFD platform contract.
	if runtime.GOOS == "windows" {
		if _, fErr := NewEventFromSyncFenceFD(env, 7, false); !errors.Is(fErr, ErrUnsupported) {
			t.Fatalf("Windows NewEventFromSyncFenceFD = %v, want ErrUnsupported", fErr)
		}
		ev2, _ := NewManagedEvent(env, EventTypeCustom)
		if _, fErr := ev2.SyncFenceFD(); !errors.Is(fErr, ErrUnsupported) {
			t.Fatalf("Windows SyncFenceFD = %v, want ErrUnsupported", fErr)
		}
		if _, fErr := ev2.DupFD(); !errors.Is(fErr, ErrUnsupported) {
			t.Fatalf("Windows DupFD = %v, want ErrUnsupported", fErr)
		}
		_ = ev2.Close()
	} else {
		fdEv, fErr := NewEventFromSyncFenceFD(env, 7, true)
		if fErr != nil {
			t.Fatalf("NewEventFromSyncFenceFD: %v", fErr)
		}
		if st.lastFD != 7 || st.lastOwns != 1 {
			t.Fatalf("unexpected fd/owns: %d/%d", st.lastFD, st.lastOwns)
		}
		if got, sErr := fdEv.SyncFenceFD(); sErr != nil || got != 7 {
			t.Fatalf("SyncFenceFD() = (%d, %v), want (7, nil)", got, sErr)
		}
		if dup, dErr := fdEv.DupFD(); dErr != nil || dup != 17 {
			t.Fatalf("DupFD() = (%d, %v), want (17, nil)", dup, dErr)
		}
		_ = fdEv.Close()
	}

	// Ownership transfer via TensorBuffer.SetEvent.
	buf := &TensorBuffer{syms: syms, handle: 0x500}
	if sErr := buf.SetEvent(nil); !errors.Is(sErr, ErrInvalidArgument) {
		t.Fatalf("buf.SetEvent(nil) = %v, want ErrInvalidArgument", sErr)
	}

	txEv, err := NewManagedEvent(env, EventTypeCustom)
	if err != nil {
		t.Fatalf("NewManagedEvent for SetEvent: %v", err)
	}
	txHandle := txEv.handle

	// Failed SetEvent keeps ownership with caller.
	st.setErr = int32(StatusErrorUnsupported)
	if sErr := buf.SetEvent(txEv); !errors.Is(sErr, ErrUnsupported) {
		t.Fatalf("failing SetEvent = %v, want ErrUnsupported", sErr)
	}
	if !txEv.Owned() {
		t.Fatal("failed SetEvent must retain caller ownership")
	}
	st.setErr = 0

	// Successful SetEvent transfers ownership to buf.
	destroyedBefore := len(st.destroyed)
	if sErr := buf.SetEvent(txEv); sErr != nil {
		t.Fatalf("buf.SetEvent: %v", sErr)
	}
	if txEv.Owned() {
		t.Fatal("event should no longer be caller-owned after SetEvent")
	}
	if cErr := txEv.Close(); cErr != nil {
		t.Fatalf("txEv.Close() after transfer = %v, want nil", cErr)
	}
	if len(st.destroyed) != destroyedBefore {
		t.Fatalf("DestroyEvent called on transferred event: %v", st.destroyed)
	}

	// Borrowed event returned by buf.Event() cannot be destroyed or re-attached.
	borrowed, err := buf.Event()
	if err != nil || borrowed == nil {
		t.Fatalf("buf.Event() = (%v, %v)", borrowed, err)
	}
	if borrowed.Owned() {
		t.Fatal("borrowed event must not be owned")
	}
	if cErr := borrowed.Close(); cErr != nil {
		t.Fatalf("borrowed.Close() = %v, want nil", cErr)
	}
	if len(st.destroyed) != destroyedBefore {
		t.Fatalf("DestroyEvent called on borrowed event")
	}
	otherBuf := &TensorBuffer{syms: syms, handle: 0x501}
	if sErr := otherBuf.SetEvent(borrowed); !errors.Is(sErr, ErrInvalidArgument) {
		t.Fatalf("otherBuf.SetEvent(borrowed) = %v, want ErrInvalidArgument", sErr)
	}

	// Event remains usable until ClearEvent bumps eventGen.
	if _, tErr := txEv.Type(); tErr != nil {
		t.Fatalf("txEv.Type() while attached: %v", tErr)
	}
	if cErr := buf.ClearEvent(); cErr != nil {
		t.Fatalf("buf.ClearEvent(): %v", cErr)
	}
	if len(st.destroyed) != destroyedBefore+1 || st.destroyed[len(st.destroyed)-1] != txHandle {
		t.Fatalf("expected ClearEvent to destroy transferred handle %#x, got %v", txHandle, st.destroyed)
	}
	if _, tErr := txEv.Type(); !errors.Is(tErr, ErrClosed) {
		t.Fatalf("txEv.Type() after ClearEvent = %v, want ErrClosed", tErr)
	}
	if _, tErr := borrowed.Type(); !errors.Is(tErr, ErrClosed) {
		t.Fatalf("borrowed.Type() after ClearEvent = %v, want ErrClosed", tErr)
	}
}
