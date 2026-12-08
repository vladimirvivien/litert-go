package litert

import (
	"context"
	"errors"
	"runtime"
	"slices"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestOpenModelFromFDGuards(t *testing.T) {
	if runtime.GOOS == "windows" {
		if _, err := OpenModelFromFD(nil, 0, 0, 1); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Windows OpenModelFromFD: expected ErrUnsupported, got %v", err)
		}
		if _, err := OpenFD(context.Background(), 0, 0, 1); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("Windows OpenFD: expected ErrUnsupported, got %v", err)
		}
		return
	}

	if _, err := OpenModelFromFD(nil, 0, 0, 10); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed env OpenModelFromFD: expected ErrClosed, got %v", err)
	}
	env := &Environment{syms: capi.NewSymbols(nil), handle: 0x10}
	if _, err := OpenModelFromFD(env, -1, 0, 10); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("negative fd: expected ErrInvalidArgument, got %v", err)
	}
	if _, err := OpenModelFromFD(env, 3, 0, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("zero size: expected ErrInvalidArgument, got %v", err)
	}
}

func TestExternalTensorBindingValidationAndPinRetention(t *testing.T) {
	// Closed / argument validation guards.
	if err := (&Options{}).AddExternalTensorBinding("sig", "t", []byte{1}); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Options.AddExternalTensorBinding: expected ErrClosed, got %v", err)
	}
	oGuard := &Options{syms: capi.NewSymbols(nil), handle: 0x10}
	if err := oGuard.AddExternalTensorBinding("sig", "", []byte{1}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("empty tensorName: expected ErrInvalidArgument, got %v", err)
	}
	if err := oGuard.AddExternalTensorBinding("sig", "t", nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("empty data: expected ErrInvalidArgument, got %v", err)
	}

	var pin runtime.Pinner
	t.Cleanup(pin.Unpin)
	subName := capi.CBytes("main")
	pin.Pin(&subName[0])

	var boundSig, boundName string
	var boundPtr unsafe.Pointer
	var boundLen int32

	createOptsCB := purego.NewCallback(func(out *uintptr) uintptr {
		*out = 0x101
		return 0
	})
	setAccelCB := purego.NewCallback(func(_, _ uintptr) uintptr { return 0 })
	destroyOptsCB := purego.NewCallback(func(_ uintptr) uintptr { return 0 })
	addExtCB := purego.NewCallback(func(_ uintptr, sigPtr, namePtr, dataPtr unsafe.Pointer, sz int32) uintptr {
		boundSig = capi.GoString(sigPtr)
		boundName = capi.GoString(namePtr)
		boundPtr = dataPtr
		boundLen = sz
		return 0
	})
	compileCB := purego.NewCallback(func(_, _, _ uintptr, out *uintptr) uintptr {
		*out = 0x202
		return 0
	})
	destroyCompileCB := purego.NewCallback(func(_ uintptr) uintptr { return 0 })
	numSigCB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 0
		return 0
	})
	mainIdxCB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 0
		return 0
	})
	subHandleCB := purego.NewCallback(func(_ uintptr, _ uint64, out *uintptr) uintptr {
		*out = 0x303
		return 0
	})
	subNameCB := purego.NewCallback(func(_ uintptr, out *unsafe.Pointer) uintptr {
		*out = unsafe.Pointer(&subName[0])
		return 0
	})
	zeroCountCB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 0
		return 0
	})

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtCreateOptions":
			return ffi.Fun{Addr: createOptsCB, Cif: &cif}, nil
		case "LiteRtSetOptionsHardwareAccelerators":
			return ffi.Fun{Addr: setAccelCB, Cif: &cif}, nil
		case "LiteRtDestroyOptions":
			return ffi.Fun{Addr: destroyOptsCB, Cif: &cif}, nil
		case "LiteRtAddExternalTensorBinding":
			return ffi.Fun{Addr: addExtCB, Cif: &cif}, nil
		case "LiteRtCreateCompiledModel":
			return ffi.Fun{Addr: compileCB, Cif: &cif}, nil
		case "LiteRtDestroyCompiledModel":
			return ffi.Fun{Addr: destroyCompileCB, Cif: &cif}, nil
		case "LiteRtGetNumModelSignatures":
			return ffi.Fun{Addr: numSigCB, Cif: &cif}, nil
		case "LiteRtGetMainModelSubgraphIndex":
			return ffi.Fun{Addr: mainIdxCB, Cif: &cif}, nil
		case "LiteRtGetModelSubgraph":
			return ffi.Fun{Addr: subHandleCB, Cif: &cif}, nil
		case "LiteRtGetSubgraphName":
			return ffi.Fun{Addr: subNameCB, Cif: &cif}, nil
		case "LiteRtGetNumSubgraphInputs", "LiteRtGetNumSubgraphOutputs":
			return ffi.Fun{Addr: zeroCountCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed: " + name)
		}
	}

	syms := capi.NewSymbols(prep)
	env := &Environment{syms: syms, handle: 0x10}
	model := &Model{syms: syms, handle: 0x20}

	opts, err := newOptionsWithSymbols(syms, AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	payload := []byte{10, 20, 30, 40, 50, 60, 70, 80}
	if addErr := opts.AddExternalTensorBinding("serving_default", "kv_cache", payload); addErr != nil {
		_ = opts.Close()
		t.Fatalf("AddExternalTensorBinding: %v", addErr)
	}
	if boundSig != "serving_default" || boundName != "kv_cache" || boundLen != int32(len(payload)) || boundPtr == nil {
		_ = opts.Close()
		t.Fatalf("unexpected bound metadata: sig=%q name=%q len=%d ptr=%v", boundSig, boundName, boundLen, boundPtr)
	}

	cm, err := Compile(env, model, opts)
	if err != nil {
		_ = opts.Close()
		t.Fatalf("Compile: %v", err)
	}
	if len(cm.externalPins) != 3 || cm.externalPins[2].refs.Load() != 2 {
		_ = cm.Close()
		_ = opts.Close()
		t.Fatalf("expected refcount 2 across Options and CompiledModel")
	}

	// Closing Options must NOT unpin CompiledModel's retained external buffers.
	if closeErr := opts.Close(); closeErr != nil {
		_ = cm.Close()
		t.Fatalf("opts.Close: %v", closeErr)
	}
	runtime.GC()
	runtime.GC()

	if cm.externalPins[2].refs.Load() != 1 {
		_ = cm.Close()
		t.Fatalf("expected refcount 1 after Options.Close, got %d", cm.externalPins[2].refs.Load())
	}
	gotSlice := unsafe.Slice((*byte)(boundPtr), int(boundLen))
	if !slices.Equal(gotSlice, payload) {
		_ = cm.Close()
		t.Fatalf("pinned external bytes corrupted after Options.Close+GC: %v", gotSlice)
	}

	// Closing CompiledModel releases final reference and clears pinned slice refs.
	dataRef := cm.externalPins[2]
	if closeErr := cm.Close(); closeErr != nil {
		t.Fatalf("cm.Close: %v", closeErr)
	}
	if dataRef.refs.Load() != 0 || dataRef.data != nil {
		t.Fatalf("expected final ref release on CompiledModel.Close, got refs=%d dataNil=%v", dataRef.refs.Load(), dataRef.data == nil)
	}

	// Verify openConfig cloning of externalBindings.
	cfg := openConfig{accel: AccelCPU}
	WithExternalTensorBinding("s", "t", payload).applyOpen(&cfg)
	cloned := cfg.clone()
	cfg.externalBindings[0].tensorName = "mutated"
	if cloned.externalBindings[0].tensorName != "t" {
		t.Fatalf("openConfig.clone did not clone externalBindings")
	}
}

func TestRunWithOptionsGuardsAndMockDispatch(t *testing.T) {
	ctx := context.Background()
	closedCM := &CompiledModel{}
	closedOpts := &Options{}

	if err := closedCM.RunWithOptions(ctx, 0, nil, nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closedCM.RunWithOptions: expected ErrClosed, got %v", err)
	}
	if _, err := closedCM.RunAsyncWithOptions(ctx, 0, nil, nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closedCM.RunAsyncWithOptions: expected ErrClosed, got %v", err)
	}
	if err := (&Runner{}).RunWithOptions(ctx, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Runner.RunWithOptions: expected ErrClosed, got %v", err)
	}
	if _, err := (&Runner{}).RunAsyncWithOptions(ctx, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Runner.RunAsyncWithOptions: expected ErrClosed, got %v", err)
	}

	var gotSyncOpt, gotAsyncOpt atomic.Uintptr
	var syncCalls, asyncCalls, clearEvents atomic.Int32

	runOptsCB := purego.NewCallback(func(_, _, _, _, _, _, optH uintptr) uintptr {
		syncCalls.Add(1)
		gotSyncOpt.Store(optH)
		return 0
	})
	runAsyncOptsCB := purego.NewCallback(func(_, _, _, _, _, _ uintptr, asyncPtr *byte, optH uintptr) uintptr {
		asyncCalls.Add(1)
		gotAsyncOpt.Store(optH)
		*asyncPtr = 1
		return 0
	})
	clearEventCB := purego.NewCallback(func(_ uintptr) uintptr {
		clearEvents.Add(1)
		return 0
	})

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtRunCompiledModelWithOptions":
			return ffi.Fun{Addr: runOptsCB, Cif: &cif}, nil
		case "LiteRtRunCompiledModelAsyncWithOptions":
			return ffi.Fun{Addr: runAsyncOptsCB, Cif: &cif}, nil
		case "LiteRtClearTensorBufferEvent":
			return ffi.Fun{Addr: clearEventCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed: " + name)
		}
	}

	syms := capi.NewSymbols(prep)
	cm := &CompiledModel{syms: syms, handle: 0x100}
	outBuf := &TensorBuffer{syms: syms, handle: 0x200}
	runOpts := &Options{syms: syms, handle: 0x333}

	if err := cm.RunWithOptions(ctx, 0, nil, nil, closedOpts); !errors.Is(err, ErrClosed) {
		t.Fatalf("RunWithOptions closed opts: expected ErrClosed, got %v", err)
	}
	if _, err := cm.RunAsyncWithOptions(ctx, 0, nil, nil, closedOpts); !errors.Is(err, ErrClosed) {
		t.Fatalf("RunAsyncWithOptions closed opts: expected ErrClosed, got %v", err)
	}

	if err := cm.RunWithOptions(ctx, 0, nil, []*TensorBuffer{outBuf}, runOpts); err != nil {
		t.Fatalf("cm.RunWithOptions: %v", err)
	}
	if syncCalls.Load() != 1 || gotSyncOpt.Load() != runOpts.handle {
		t.Fatalf("cm.RunWithOptions optH=%#x, want %#x", gotSyncOpt.Load(), runOpts.handle)
	}
	if err := cm.RunWithOptions(ctx, 0, nil, []*TensorBuffer{outBuf}, nil); err != nil {
		t.Fatalf("cm.RunWithOptions(nil): %v", err)
	}
	if gotSyncOpt.Load() != 0 {
		t.Fatalf("cm.RunWithOptions(nil) optH=%#x, want 0", gotSyncOpt.Load())
	}

	isAsync, err := cm.RunAsyncWithOptions(ctx, 0, nil, []*TensorBuffer{outBuf}, runOpts)
	if err != nil || !isAsync || gotAsyncOpt.Load() != runOpts.handle {
		t.Fatalf("cm.RunAsyncWithOptions: async=%v opt=%#x err=%v", isAsync, gotAsyncOpt.Load(), err)
	}

	runner, err := NewRunner(cm, 0, nil, []*TensorBuffer{outBuf})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	if rErr := runner.RunWithOptions(ctx, closedOpts); !errors.Is(rErr, ErrClosed) {
		t.Fatalf("runner.RunWithOptions(closedOpts): expected ErrClosed, got %v", rErr)
	}
	if rErr := runner.RunWithOptions(ctx, runOpts); rErr != nil {
		t.Fatalf("runner.RunWithOptions: %v", rErr)
	}
	if gotSyncOpt.Load() != runOpts.handle {
		t.Fatalf("runner.RunWithOptions optH=%#x, want %#x", gotSyncOpt.Load(), runOpts.handle)
	}
	if rErr := runner.RunWithOptions(ctx, nil); rErr != nil {
		t.Fatalf("runner.RunWithOptions(nil): %v", rErr)
	}
	if gotSyncOpt.Load() != 0 {
		t.Fatalf("runner.RunWithOptions(nil) optH=%#x, want 0", gotSyncOpt.Load())
	}

	prevClear := clearEvents.Load()
	rAsync, err := runner.RunAsyncWithOptions(ctx, runOpts)
	if err != nil || !rAsync || gotAsyncOpt.Load() != runOpts.handle {
		t.Fatalf("runner.RunAsyncWithOptions: async=%v opt=%#x err=%v", rAsync, gotAsyncOpt.Load(), err)
	}
	// Subsequent sync RunWithOptions must clear stale event from async run.
	if rErr := runner.RunWithOptions(ctx, nil); rErr != nil {
		t.Fatalf("runner.RunWithOptions post-async: %v", rErr)
	}
	if clearEvents.Load() <= prevClear+1 {
		t.Fatalf("expected stale event cleanup after async run, clearEvents=%d (prev=%d)", clearEvents.Load(), prevClear)
	}

	// Verify RunOption WithRunOptions populates runConfig.
	var rCfg runConfig
	WithRunOptions(runOpts).applyRun(&rCfg)
	if rCfg.runOpts != runOpts {
		t.Fatalf("WithRunOptions did not set runConfig.runOpts")
	}
	var pCfg poolConfig
	optShape := map[string]tensor.Shape{"x": {1, 2}}
	WithSignature("serving_default").applyPool(&pCfg)
	WithInputShapes(optShape).applyPool(&pCfg)
	WithPoolCompileOptions(WithAccelerator(AccelCPU)).applyPool(&pCfg)
	if !pCfg.sig.hasKey || !pCfg.inputShapes["x"].Equal(tensor.Shape{1, 2}) || len(pCfg.compileOpts) != 1 {
		t.Fatalf("unexpected poolConfig: %+v", pCfg)
	}
}
