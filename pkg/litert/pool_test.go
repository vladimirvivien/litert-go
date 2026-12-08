package litert

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type mockPoolHarness struct {
	pin            runtime.Pinner
	syms           *capi.Symbols
	compileCalls   atomic.Int32
	compileFailOn  atomic.Int32
	compiledLive   atomic.Int32
	buffersLive    atomic.Int32
	runCalls       atomic.Int32
	dynamicInput   bool
	tensorRawType  []byte
	inputLayoutRaw []byte
	outLayoutRaw   []byte
	slotMem        [4]byte
}

func newMockPoolHarness(t *testing.T, dynamicInput bool) *mockPoolHarness {
	t.Helper()
	h := &mockPoolHarness{dynamicInput: dynamicInput}
	t.Cleanup(h.pin.Unpin)

	shape := []int32{1, 1}
	if dynamicInput {
		shape = []int32{-1, 1}
	}
	var err error
	h.tensorRawType, err = capi.EncodeRankedTensorType(int32(ElementFloat32), shape)
	if err != nil {
		t.Fatal(err)
	}
	h.inputLayoutRaw, err = capi.EncodeLayout(capi.Layout{Rank: 2, Dimensions: []int32{1, 1}})
	if err != nil {
		t.Fatal(err)
	}
	h.outLayoutRaw, err = capi.EncodeLayout(capi.Layout{Rank: 2, Dimensions: []int32{1, 1}})
	if err != nil {
		t.Fatal(err)
	}

	subName := capi.CBytes("main")
	inName := capi.CBytes("x")
	outName := capi.CBytes("y")
	h.pin.Pin(&subName[0])
	h.pin.Pin(&inName[0])
	h.pin.Pin(&outName[0])
	h.pin.Pin(&h.slotMem[0])

	const (
		inTensor  uintptr = 0x3001
		outTensor uintptr = 0x3002
	)
	var nextCM atomic.Uintptr
	var nextBuf atomic.Uintptr
	nextCM.Store(0x4000)
	nextBuf.Store(0x5000)

	ok0CB := purego.NewCallback(func(_ uintptr) uintptr { return 0 })
	createOptsCB := purego.NewCallback(func(out *uintptr) uintptr {
		*out = 0x1100
		return 0
	})
	setAccelCB := purego.NewCallback(func(_, _ uintptr) uintptr { return 0 })
	compileCB := purego.NewCallback(func(_, _, _ uintptr, out *uintptr) uintptr {
		n := h.compileCalls.Add(1)
		if failAt := h.compileFailOn.Load(); failAt > 0 && n == failAt {
			return uintptr(StatusErrorCompilation)
		}
		h.compiledLive.Add(1)
		*out = nextCM.Add(1)
		return 0
	})
	destroyCompileCB := purego.NewCallback(func(_ uintptr) uintptr {
		h.compiledLive.Add(-1)
		return 0
	})
	zeroU64CB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 0
		return 0
	})
	oneU64CB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 1
		return 0
	})
	subHandleCB := purego.NewCallback(func(_ uintptr, _ uint64, out *uintptr) uintptr {
		*out = 0x2000
		return 0
	})
	subNameCB := purego.NewCallback(func(_ uintptr, out *unsafe.Pointer) uintptr {
		*out = unsafe.Pointer(&subName[0])
		return 0
	})
	subInCB := purego.NewCallback(func(_ uintptr, _ uint64, out *uintptr) uintptr {
		*out = inTensor
		return 0
	})
	subOutCB := purego.NewCallback(func(_ uintptr, _ uint64, out *uintptr) uintptr {
		*out = outTensor
		return 0
	})
	tensorNameCB := purego.NewCallback(func(th uintptr, out *unsafe.Pointer) uintptr {
		if th == inTensor {
			*out = unsafe.Pointer(&inName[0])
		} else {
			*out = unsafe.Pointer(&outName[0])
		}
		return 0
	})
	zeroI32CB := purego.NewCallback(func(_ uintptr, out *int32) uintptr {
		*out = 0
		return 0
	})
	rankedCB := purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
		copy(unsafe.Slice((*byte)(out), capi.RankedTensorTypeSize), h.tensorRawType)
		return 0
	})
	reqCB := purego.NewCallback(func(_, _, _ uintptr, out *uintptr) uintptr {
		*out = 0x6000
		return 0
	})
	inLayoutCB := purego.NewCallback(func(_, _, _ uintptr, out unsafe.Pointer) uintptr {
		copy(unsafe.Slice((*byte)(out), capi.LayoutSize), h.inputLayoutRaw)
		return 0
	})
	outLayoutsCB := purego.NewCallback(func(_, _ uintptr, n uint64, out unsafe.Pointer, _ uint8) uintptr {
		for i := range int(n) {
			dst := unsafe.Slice((*byte)(unsafe.Add(out, i*capi.LayoutSize)), capi.LayoutSize)
			copy(dst, h.outLayoutRaw)
		}
		return 0
	})
	resizeCB := purego.NewCallback(func(_, _, _, _ uintptr, _ uint64) uintptr { return 0 })
	createBufCB := purego.NewCallback(func(_, _, _ uintptr, out *uintptr) uintptr {
		h.buffersLive.Add(1)
		*out = nextBuf.Add(1)
		return 0
	})
	destroyBufCB := purego.NewCallback(func(_ uintptr) uintptr {
		h.buffersLive.Add(-1)
		return 0
	})
	bufSizeCB := purego.NewCallback(func(_ uintptr, out *uint64) uintptr {
		*out = 4
		return 0
	})
	bufTypeCB := purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
		raw, _ := capi.EncodeRankedTensorType(int32(ElementFloat32), []int32{1, 1})
		copy(unsafe.Slice((*byte)(out), capi.RankedTensorTypeSize), raw)
		return 0
	})
	lockCB := purego.NewCallback(func(_ uintptr, addrOut *unsafe.Pointer, _ int32) uintptr {
		*addrOut = unsafe.Pointer(&h.slotMem[0])
		return 0
	})
	unlockCB := purego.NewCallback(func(_ uintptr) uintptr { return 0 })
	runCB := purego.NewCallback(func(_, _, _, _, _, _ uintptr) uintptr {
		h.runCalls.Add(1)
		binary.LittleEndian.PutUint32(h.slotMem[:], math.Float32bits(42.5))
		return 0
	})

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtDestroyEnvironment", "LiteRtDestroyModel", "LiteRtDestroyOptions":
			return ffi.Fun{Addr: ok0CB, Cif: &cif}, nil
		case "LiteRtCreateOptions":
			return ffi.Fun{Addr: createOptsCB, Cif: &cif}, nil
		case "LiteRtSetOptionsHardwareAccelerators":
			return ffi.Fun{Addr: setAccelCB, Cif: &cif}, nil
		case "LiteRtCreateCompiledModel":
			return ffi.Fun{Addr: compileCB, Cif: &cif}, nil
		case "LiteRtDestroyCompiledModel":
			return ffi.Fun{Addr: destroyCompileCB, Cif: &cif}, nil
		case "LiteRtGetNumModelSignatures", "LiteRtGetMainModelSubgraphIndex":
			return ffi.Fun{Addr: zeroU64CB, Cif: &cif}, nil
		case "LiteRtGetNumSubgraphInputs", "LiteRtGetNumSubgraphOutputs":
			return ffi.Fun{Addr: oneU64CB, Cif: &cif}, nil
		case "LiteRtGetModelSubgraph":
			return ffi.Fun{Addr: subHandleCB, Cif: &cif}, nil
		case "LiteRtGetSubgraphName":
			return ffi.Fun{Addr: subNameCB, Cif: &cif}, nil
		case "LiteRtGetSubgraphInput":
			return ffi.Fun{Addr: subInCB, Cif: &cif}, nil
		case "LiteRtGetSubgraphOutput":
			return ffi.Fun{Addr: subOutCB, Cif: &cif}, nil
		case "LiteRtGetTensorName":
			return ffi.Fun{Addr: tensorNameCB, Cif: &cif}, nil
		case "LiteRtGetTensorTypeId", "LiteRtGetQuantizationTypeId":
			return ffi.Fun{Addr: zeroI32CB, Cif: &cif}, nil
		case "LiteRtGetRankedTensorType":
			return ffi.Fun{Addr: rankedCB, Cif: &cif}, nil
		case "LiteRtGetCompiledModelInputBufferRequirements", "LiteRtGetCompiledModelOutputBufferRequirements":
			return ffi.Fun{Addr: reqCB, Cif: &cif}, nil
		case "LiteRtGetCompiledModelInputTensorLayout":
			return ffi.Fun{Addr: inLayoutCB, Cif: &cif}, nil
		case "LiteRtGetCompiledModelOutputTensorLayouts":
			return ffi.Fun{Addr: outLayoutsCB, Cif: &cif}, nil
		case "LiteRtCompiledModelResizeInputTensorNonStrict":
			return ffi.Fun{Addr: resizeCB, Cif: &cif}, nil
		case "LiteRtCreateManagedTensorBufferFromRequirements":
			return ffi.Fun{Addr: createBufCB, Cif: &cif}, nil
		case "LiteRtDestroyTensorBuffer":
			return ffi.Fun{Addr: destroyBufCB, Cif: &cif}, nil
		case "LiteRtGetTensorBufferPackedSize":
			return ffi.Fun{Addr: bufSizeCB, Cif: &cif}, nil
		case "LiteRtGetTensorBufferTensorType":
			return ffi.Fun{Addr: bufTypeCB, Cif: &cif}, nil
		case "LiteRtLockTensorBuffer":
			return ffi.Fun{Addr: lockCB, Cif: &cif}, nil
		case "LiteRtUnlockTensorBuffer":
			return ffi.Fun{Addr: unlockCB, Cif: &cif}, nil
		case "LiteRtRunCompiledModel":
			return ffi.Fun{Addr: runCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed: " + name)
		}
	}

	h.syms = capi.NewSymbols(prep)
	return h
}

func (h *mockPoolHarness) newEngine() *Engine {
	env := &Environment{syms: h.syms, handle: 0x10}
	model := &Model{syms: h.syms, handle: 0x20}
	cm, err := Compile(env, model, nil)
	if err != nil {
		panic(err)
	}
	return &Engine{
		env:        env,
		model:      model,
		cm:         cm,
		compileCfg: openConfig{accel: AccelCPU},
		state: shapeState{
			cm:             cm,
			activeShapes:   make(map[int][]tensor.Shape),
			activeOutTypes: make(map[int][]TensorType),
		},
		pools: make(map[*RunnerPool]struct{}),
	}
}

func TestRunnerPoolGuardsLifecycleAndRollback(t *testing.T) {
	ctx := context.Background()

	// Nil / closed pool & engine guards.
	var nilPool *RunnerPool
	if err := nilPool.Close(); err != nil {
		t.Fatalf("nilPool.Close: %v", err)
	}
	nilPool.Release(nil)
	if nilPool.Size() != 0 || nilPool.Available() != 0 || nilPool.Signature() != nil {
		t.Fatalf("nilPool Size/Available/Signature should be zero")
	}
	if _, err := nilPool.ParsedMetadata(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilPool.ParsedMetadata: expected ErrClosed, got %v", err)
	}
	if _, err := nilPool.Acquire(ctx); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilPool.Acquire: expected ErrClosed, got %v", err)
	}
	if err := nilPool.Do(ctx, func(*Runner) error { return nil }); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilPool.Do: expected ErrClosed, got %v", err)
	}
	if _, err := nilPool.Run(ctx, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilPool.Run: expected ErrClosed, got %v", err)
	}
	if _, err := (&Engine{}).NewRunnerPool(2); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Engine.NewRunnerPool: expected ErrClosed, got %v", err)
	}
	if err := (&Engine{}).Do(ctx, func(*Runner) error { return nil }); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Engine.Do: expected ErrClosed, got %v", err)
	}

	// Partial initialization rollback on 3rd slot compile failure.
	hFail := newMockPoolHarness(t, false)
	engFail := hFail.newEngine()
	defer func() { _ = engFail.Close() }()
	hFail.compileFailOn.Store(4) // 1 initial engine compile + 2 pool slots succeed, 3rd pool slot fails
	if _, err := engFail.NewRunnerPool(3); !errors.Is(err, ErrCompilation) {
		t.Fatalf("expected ErrCompilation on 3rd slot fail, got %v", err)
	}
	if hFail.compiledLive.Load() != 1 || hFail.buffersLive.Load() != 0 {
		t.Fatalf("partial init leaked pool resources: compiledLive=%d buffersLive=%d", hFail.compiledLive.Load(), hFail.buffersLive.Load())
	}

	// Dynamic model pool without WithInputShapes: Acquire rejects cleanly while pool.Run works.
	hDyn := newMockPoolHarness(t, true)
	engDyn := hDyn.newEngine()
	dynPool, err := engDyn.NewRunnerPool(2)
	if err != nil {
		_ = engDyn.Close()
		t.Fatalf("engDyn.NewRunnerPool: %v", err)
	}
	if _, aErr := dynPool.Acquire(ctx); !errors.Is(aErr, ErrInvalidArgument) || dynPool.Available() != 2 {
		_ = engDyn.Close()
		t.Fatalf("dynamic Acquire without WithInputShapes: err=%v avail=%d", aErr, dynPool.Available())
	}
	dynOut, err := dynPool.Run(ctx, Inputs{"x": []float32{1.0}}, WithInputShapes(map[string]tensor.Shape{"x": {1, 1}}))
	if err != nil {
		_ = engDyn.Close()
		t.Fatalf("dynPool.Run: %v", err)
	}
	if got, fsErr := dynOut.FirstSlice[float32](); fsErr != nil || len(got) != 1 || got[0] != 42.5 {
		_ = engDyn.Close()
		t.Fatalf("dynPool.Run output = %v, %v", got, fsErr)
	}
	if cErr := engDyn.Close(); cErr != nil {
		t.Fatalf("engDyn.Close: %v", cErr)
	}
	if hDyn.compiledLive.Load() != 0 || hDyn.buffersLive.Load() != 0 {
		t.Fatalf("engDyn.Close leaked: compiled=%d bufs=%d", hDyn.compiledLive.Load(), hDyn.buffersLive.Load())
	}

	// Full ownership, Close guard on leased runner, double-Release, Do error, saturation, Engine.Close wait.
	h := newMockPoolHarness(t, false)
	eng := h.newEngine()
	if _, zErr := eng.NewRunnerPool(0); !errors.Is(zErr, ErrInvalidArgument) {
		t.Fatalf("size=0: expected ErrInvalidArgument, got %v", zErr)
	}

	if err = eng.Do(ctx, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Engine.Do(nil): expected ErrInvalidArgument, got %v", err)
	}
	canceledCtx, cancelFn := context.WithCancel(ctx)
	cancelFn()
	if err = eng.Do(canceledCtx, func(*Runner) error { return nil }); !errors.Is(err, context.Canceled) {
		t.Fatalf("Engine.Do(canceled): expected Canceled, got %v", err)
	}
	if err = eng.Do(ctx, func(r *Runner) error {
		if r.Signature() == nil || r.Signature().Key() != "main" {
			t.Fatalf("Runner.Signature() = %v, want main", r.Signature())
		}
		if wErr := r.Input(0).WriteSlice([]float32{1.0}); wErr != nil {
			return wErr
		}
		if runErr := r.Run(ctx); runErr != nil {
			return runErr
		}
		got, rErr := r.Output(0).ReadSlice[float32]()
		if rErr != nil || len(got) != 1 || got[0] != 42.5 {
			t.Fatalf("Engine.Do ReadSlice = %v, %v", got, rErr)
		}
		return nil
	}); err != nil {
		t.Fatalf("Engine.Do success path: %v", err)
	}
	if h.buffersLive.Load() != 0 {
		t.Fatalf("Engine.Do leaked buffers: %d", h.buffersLive.Load())
	}

	pool, err := eng.NewRunnerPool(2)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}
	if pool.Signature() == nil || pool.Signature().Key() != "main" {
		t.Fatalf("pool.Signature() = %v, want main", pool.Signature())
	}
	if pool.Size() != 2 || pool.Available() != 2 {
		t.Fatalf("Size=%d Avail=%d, want 2/2", pool.Size(), pool.Available())
	}
	if err = pool.Do(ctx, nil); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Do(nil): expected ErrInvalidArgument, got %v", err)
	}
	sentinel := errors.New("callback boom")
	if err = pool.Do(ctx, func(*Runner) error { return sentinel }); !errors.Is(err, sentinel) || pool.Available() != 2 {
		t.Fatalf("Do(err): err=%v avail=%d", err, pool.Available())
	}

	r1, err := pool.Acquire(ctx)
	if err != nil || pool.Available() != 1 {
		t.Fatalf("Acquire r1: err=%v avail=%d", err, pool.Available())
	}
	if closeErr := r1.Close(); !errors.Is(closeErr, ErrInvalidArgument) {
		t.Fatalf("pooled Runner.Close: expected ErrInvalidArgument, got %v", closeErr)
	}
	r2, err := pool.Acquire(ctx)
	if err != nil || pool.Available() != 0 {
		t.Fatalf("Acquire r2: err=%v avail=%d", err, pool.Available())
	}

	toCtx, cancel := context.WithTimeout(ctx, 20*time.Millisecond)
	defer cancel()
	if _, err = pool.Acquire(toCtx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("saturated Acquire: expected DeadlineExceeded, got %v", err)
	}

	// Double release must not corrupt avail capacity.
	pool.Release(r2)
	pool.Release(r2)
	if pool.Available() != 1 {
		t.Fatalf("Available after double Release = %d, want 1", pool.Available())
	}

	// Blocked waiter receives ErrClosed when pool closes; Close waits for r1 lease.
	waitErrCh := make(chan error, 1)
	r3, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		_, aErr := pool.Acquire(ctx)
		waitErrCh <- aErr
	}()
	time.Sleep(15 * time.Millisecond)

	engClosedCh := make(chan error, 1)
	go func() {
		engClosedCh <- eng.Close()
	}()
	time.Sleep(25 * time.Millisecond)
	select {
	case unexpected := <-engClosedCh:
		t.Fatalf("Engine.Close returned early while runners still leased: %v", unexpected)
	default:
	}

	if waitErr := <-waitErrCh; !errors.Is(waitErr, ErrClosed) {
		t.Fatalf("blocked waiter expected ErrClosed, got %v", waitErr)
	}

	pool.Release(r1)
	pool.Release(r3)
	if closeErr := <-engClosedCh; closeErr != nil {
		t.Fatalf("Engine.Close: %v", closeErr)
	}
	if h.compiledLive.Load() != 0 || h.buffersLive.Load() != 0 {
		t.Fatalf("Engine.Close leaked after draining pool: compiled=%d bufs=%d", h.compiledLive.Load(), h.buffersLive.Load())
	}
}
