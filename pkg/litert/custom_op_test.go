package litert

import (
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

type stubCustomOp struct {
	initData    []byte
	initErr     error
	layoutErr   error
	runErr      error
	closeErr    error
	panicIn     string
	initCalls   atomic.Int32
	layoutCalls atomic.Int32
	runCalls    atomic.Int32
	closeCalls  atomic.Int32
	retained    *TensorBuffer
	mu          sync.Mutex
}

func (s *stubCustomOp) Init(data []byte) error {
	s.initCalls.Add(1)
	if s.panicIn == "init" {
		panic("boom-init")
	}
	s.mu.Lock()
	s.initData = append([]byte(nil), data...)
	s.mu.Unlock()
	return s.initErr
}

func (s *stubCustomOp) OutputLayouts(inputs []Layout) ([]Layout, error) {
	s.layoutCalls.Add(1)
	if s.panicIn == "layouts" {
		panic("boom-layouts")
	}
	if s.layoutErr != nil {
		return nil, s.layoutErr
	}
	if len(inputs) == 0 {
		return nil, ErrInvalidArgument
	}
	return []Layout{inputs[0].Clone()}, nil
}

func (s *stubCustomOp) Run(inputs, outputs []*TensorBuffer) error {
	s.runCalls.Add(1)
	if s.panicIn == "run" {
		panic("boom-run")
	}
	if len(inputs) > 0 {
		s.mu.Lock()
		s.retained = inputs[0]
		s.mu.Unlock()
		// Close on a borrowed view must be a safe no-op.
		if err := inputs[0].Close(); err != nil {
			return err
		}
	}
	return s.runErr
}

func (s *stubCustomOp) Close() error {
	s.closeCalls.Add(1)
	if s.panicIn == "destroy" {
		panic("boom-destroy")
	}
	return s.closeErr
}

func TestCustomOpValidationAndStatusMapping(t *testing.T) {
	var nilOpts *Options
	k := &stubCustomOp{}
	if err := nilOpts.AddCustomOpKernel("MyOp", 1, k); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilOpts.AddCustomOpKernel = %v, want ErrClosed", err)
	}

	opts := &Options{syms: &capi.Symbols{}, handle: 1}
	if err := opts.AddCustomOpKernel("", 1, k); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("empty name = %v, want ErrInvalidArgument", err)
	}
	if err := opts.AddCustomOpKernel("MyOp", 0, k); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("version 0 = %v, want ErrInvalidArgument", err)
	}
	if err := opts.AddCustomOpKernel("MyOp", 1, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("nil kernel = %v, want ErrInvalidArgument", err)
	}

	cases := []struct {
		err  error
		want Status
	}{
		{nil, StatusOk},
		{ErrInvalidArgument, StatusErrorInvalidArgument},
		{ErrUnsupported, StatusErrorUnsupported},
		{ErrMemoryAllocation, StatusErrorMemoryAllocationFailure},
		{ErrNotFound, StatusErrorNotFound},
		{ErrCancelled, StatusCancelled},
		{ErrIndexOOB, StatusErrorIndexOOB},
		{ErrShapeInference, StatusErrorShapeInferenceFailed},
		{errors.New("generic"), StatusErrorRuntimeFailure},
		{&Error{Op: "x", Status: StatusErrorCompilation}, StatusErrorCompilation},
	}
	for _, tc := range cases {
		if got := statusForError(tc.err); got != tc.want {
			t.Errorf("statusForError(%v) = %v, want %v", tc.err, got, tc.want)
		}
	}
}

func TestCustomOpTrampolinesAndRegistryLifecycle(t *testing.T) {
	before := customOpEntryCount()
	t.Cleanup(func() {
		if after := customOpEntryCount(); after != before {
			t.Errorf("custom op registry leak: before=%d after=%d", before, after)
		}
	})

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		switch name {
		case "LiteRtAddCustomOpKernelOption":
			return capi.PrepAddr(name, purego.NewCallback(func(_, _, _ uintptr, _ uintptr, _ uintptr) uintptr {
				return 0
			}), ret, args...)
		case "LiteRtDestroyOptions":
			return capi.PrepAddr(name, purego.NewCallback(func(_ uintptr) uintptr {
				return 0
			}), ret, args...)
		default:
			return ffi.Fun{}, errors.New("unexpected symbol: " + name)
		}
	}
	syms := capi.NewSymbols(prep)
	opts := &Options{syms: syms, handle: 0x10}

	k := &stubCustomOp{}
	if err := opts.AddCustomOpKernel("MyCustomOp", 1, k); err != nil {
		t.Fatalf("AddCustomOpKernel: %v", err)
	}
	if customOpEntryCount() != before+1 {
		t.Fatalf("expected 1 registered entry, got %d", customOpEntryCount()-before)
	}
	id := opts.customOps[0].id

	// Retain a simulated CompiledModel reference before closing Options.
	retained := opts.retainCustomOpsLocked()
	if err := opts.Close(); err != nil {
		t.Fatalf("opts.Close: %v", err)
	}
	if customOpEntryCount() != before+1 {
		t.Fatalf("entry dropped while CompiledModel still retains it")
	}

	// Init trampoline.
	payload := []byte{1, 2, 3, 4}
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&payload[0])
	if st := customOpInitTrampoline(id, uintptr(unsafe.Pointer(&payload[0])), uintptr(len(payload))); st != 0 {
		t.Fatalf("Init trampoline status = %d", st)
	}
	if len(k.initData) != 4 || k.initData[3] != 4 {
		t.Fatalf("unexpected initData: %v", k.initData)
	}

	// GetOutputLayouts trampoline.
	inRaw, err := capi.EncodeLayout(capi.Layout{Rank: 2, Dimensions: []int32{2, 3}})
	if err != nil {
		t.Fatalf("EncodeLayout: %v", err)
	}
	outRaw := make([]byte, capi.LayoutSize)
	pin.Pin(&inRaw[0])
	pin.Pin(&outRaw[0])
	if st := customOpLayoutsTrampoline(id, 1, uintptr(unsafe.Pointer(&inRaw[0])), 1, uintptr(unsafe.Pointer(&outRaw[0]))); st != 0 {
		t.Fatalf("GetOutputLayouts trampoline status = %d", st)
	}
	dec, err := capi.DecodeLayout(outRaw)
	if err != nil || len(dec.Dimensions) != 2 || dec.Dimensions[0] != 2 || dec.Dimensions[1] != 3 {
		t.Fatalf("unexpected output layout: %+v err=%v", dec, err)
	}

	// Run trampoline: borrowed views must be invalidated after Run returns.
	inHandles := []uintptr{0x201}
	outHandles := []uintptr{0x301}
	pin.Pin(&inHandles[0])
	pin.Pin(&outHandles[0])
	if st := customOpRunTrampoline(id, 1, uintptr(unsafe.Pointer(&inHandles[0])), 1, uintptr(unsafe.Pointer(&outHandles[0]))); st != 0 {
		t.Fatalf("Run trampoline status = %d", st)
	}
	if k.retained == nil || k.retained.valid() {
		t.Fatal("borrowed TensorBuffer must be invalidated after Run returns")
	}

	// Panic recovery across all callbacks.
	for _, stage := range []string{"init", "layouts", "run", "destroy"} {
		k.panicIn = stage
		var st uintptr
		switch stage {
		case "init":
			st = customOpInitTrampoline(id, 0, 0)
		case "layouts":
			st = customOpLayoutsTrampoline(id, 1, uintptr(unsafe.Pointer(&inRaw[0])), 1, uintptr(unsafe.Pointer(&outRaw[0])))
		case "run":
			st = customOpRunTrampoline(id, 1, uintptr(unsafe.Pointer(&inHandles[0])), 1, uintptr(unsafe.Pointer(&outHandles[0])))
		case "destroy":
			st = customOpDestroyTrampoline(id)
		}
		if Status(st) != StatusErrorRuntimeFailure {
			t.Fatalf("panic in %s returned status %d, want %d", stage, st, StatusErrorRuntimeFailure)
		}
	}
	k.panicIn = ""

	// Destroy trampoline calls kernel.Close() and keeps entry until release().
	if st := customOpDestroyTrampoline(id); st != 0 {
		t.Fatalf("Destroy trampoline status = %d", st)
	}
	if k.closeCalls.Load() != 2 {
		t.Fatalf("kernel.Close calls = %d, want 2", k.closeCalls.Load())
	}

	for _, e := range retained {
		e.release()
	}
	if customOpEntryCount() != before {
		t.Fatalf("entry still registered after final release: %d", customOpEntryCount())
	}
}
