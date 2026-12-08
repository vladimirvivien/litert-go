package litert_test

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestEnumStringsLayoutAndErrorFormatting(t *testing.T) {
	if got := (litert.AccelCPU | litert.AccelGPU).String(); got != "CPU|GPU" {
		t.Fatalf("Accelerator.String = %q, want CPU|GPU", got)
	}
	if got := litert.AccelNone.String(); got != "none" {
		t.Fatalf("AccelNone.String = %q, want none", got)
	}
	if got := litert.BufferHostMemory.String(); got != "host_memory" {
		t.Fatalf("BufferHostMemory.String = %q, want host_memory", got)
	}
	if got := litert.LockReadWrite.String(); got != "read_write" {
		t.Fatalf("LockReadWrite.String = %q, want read_write", got)
	}
	if got := litert.LogWarning.String(); got != "warning" {
		t.Fatalf("LogWarning.String = %q, want warning", got)
	}
	if got := litert.QuantPerTensor.String(); got != "per_tensor" {
		t.Fatalf("QuantPerTensor.String = %q, want per_tensor", got)
	}

	l := litert.Layout{
		Shape:      tensor.Shape{2, 3},
		HasStrides: true,
		Strides:    []uint32{3, 1},
	}
	if l.Rank() != 2 {
		t.Fatalf("Layout.Rank = %d, want 2", l.Rank())
	}
	cl := l.Clone()
	l.Shape[0] = 99
	l.Strides[0] = 99
	if !cl.Shape.Equal(tensor.Shape{2, 3}) || cl.Strides[0] != 3 {
		t.Fatalf("Layout.Clone aliased original: %+v", cl)
	}

	// Sentinel-only *Error must render its sentinel text instead of bare "litert: Op".
	errOnlySentinel := &litert.Error{Op: "TestOp", Sentinel: litert.ErrInvalidArgument}
	if !strings.Contains(errOnlySentinel.Error(), litert.ErrInvalidArgument.Error()) {
		t.Fatalf("sentinel-only Error.Error() = %q, missing sentinel", errOnlySentinel.Error())
	}

	// Nil Signature receivers must not panic.
	var nilSig *litert.Signature
	if nilSig.Key() != "" || nilSig.Index() != 0 || nilSig.Inputs() != nil || nilSig.Outputs() != nil || nilSig.String() != "" {
		t.Fatalf("nil Signature methods returned unexpected values")
	}
	if _, _, err := nilSig.InputSpec("x"); !errors.Is(err, litert.ErrNotFound) {
		t.Fatalf("nil Signature.InputSpec: expected ErrNotFound, got %v", err)
	}
	if err := nilSig.ValidateInputs(nil); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("nil Signature.ValidateInputs: expected ErrInvalidArgument, got %v", err)
	}

	// ByteSize overflow guard.
	huge := litert.TensorType{
		ElementType: litert.ElementFloat64,
		Shape:       tensor.Shape{math.MaxInt32, math.MaxInt32, math.MaxInt32},
	}
	if _, ok := huge.ByteSize(); ok {
		t.Fatalf("expected huge TensorType.ByteSize() overflow to return ok=false")
	}

	// RuntimeOptions.Validate rejects invalid enum values.
	badMode := litert.ErrorReporterMode(99)
	if err := (litert.RuntimeOptions{ErrorReporterMode: &badMode}).Validate(); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("invalid RuntimeOptions.Validate: expected ErrInvalidArgument, got %v", err)
	}
}

func TestLiveDynamicShapesAndPoolFixes(t *testing.T) {
	requireLiveRuntime(t)
	ctx := context.Background()

	eng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	// 1. NewRunner on unresized dynamic model without shapes (or with partial shapes) must reject cleanly.
	if _, rErr := eng.NewRunner(); !errors.Is(rErr, litert.ErrInvalidArgument) {
		t.Fatalf("unshaped dynamic NewRunner: expected ErrInvalidArgument, got %v", rErr)
	}
	if _, rErr := eng.NewRunner(litert.WithInputShape("arg0", 2, 3)); !errors.Is(rErr, litert.ErrInvalidArgument) {
		t.Fatalf("partial dynamic NewRunner: expected ErrInvalidArgument, got %v", rErr)
	}

	// 2. NewInputBuffer with WithShape works on a fresh unresized dynamic engine.
	dynInBuf, err := eng.NewInputBuffer("arg0", litert.WithShape(3, 4))
	if err != nil {
		t.Fatalf("NewInputBuffer(WithShape) on unresized dynamic engine: %v", err)
	}
	if ps, psErr := dynInBuf.PackedSize(); psErr != nil || ps != 12*4 {
		_ = dynInBuf.Close()
		t.Fatalf("dynInBuf.PackedSize = %d, %v; want 48", ps, psErr)
	}
	_ = dynInBuf.Close()

	// 3. NewRunner with concrete shapes updates r.Signature() with concrete input & output shapes.
	runner, err := eng.NewRunner(
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("NewRunner(WithInputShape): %v", err)
	}
	rSig := runner.Signature()
	if rSig == nil {
		_ = runner.Close()
		t.Fatal("runner.Signature() returned nil")
	}
	for _, in := range rSig.Inputs() {
		if !in.Type.Shape.Equal(tensor.Shape{2, 3}) {
			_ = runner.Close()
			t.Fatalf("runner.Signature() input %q shape = %v, want [2, 3]", in.Name, in.Type.Shape)
		}
	}
	if !rSig.Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 3}) {
		_ = runner.Close()
		t.Fatalf("runner.Signature() output shape = %v, want [2, 3]", rSig.Outputs()[0].Type.Shape)
	}
	_ = runner.Close()

	// 4. Partial WithInputShapes on NewRunnerPool must reject cleanly.
	if _, pErr := eng.NewRunnerPool(2, litert.WithInputShape("arg0", 2, 3)); !errors.Is(pErr, litert.ErrInvalidArgument) {
		t.Fatalf("partial NewRunnerPool: expected ErrInvalidArgument, got %v", pErr)
	}

	// 5. Unshaped dynamic pool: Acquire rejects both before and after pool.Run;
	// flat slices do NOT inherit prior slot shapes; pool.Do(ctx, fn, WithInputShape...) works concurrently!
	dynPool, err := eng.NewRunnerPool(2)
	if err != nil {
		t.Fatalf("unshaped NewRunnerPool: %v", err)
	}
	defer func() { _ = dynPool.Close() }()

	if _, aErr := dynPool.Acquire(ctx); !errors.Is(aErr, litert.ErrInvalidArgument) {
		t.Fatalf("unshaped dynPool.Acquire before Run: expected ErrInvalidArgument, got %v", aErr)
	}
	out1, err := dynPool.Run(ctx,
		litert.Inputs{
			"arg0": []float32{1, 2, 3, 4, 5, 6},
			"arg1": []float32{10, 10, 10, 10, 10, 10},
		},
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("dynPool.Run [2,3]: %v", err)
	}
	if got, sErr := out1.FirstSlice[float32](); sErr != nil || len(got) != 6 || got[5] != 16 {
		t.Fatalf("dynPool.Run [2,3] = %v, %v", got, sErr)
	}
	if _, aErr := dynPool.Acquire(ctx); !errors.Is(aErr, litert.ErrInvalidArgument) {
		t.Fatalf("unshaped dynPool.Acquire after Run must still fail: got %v", aErr)
	}
	if _, flatErr := dynPool.Run(ctx, litert.Inputs{
		"arg0": []float32{1, 2, 3, 4, 5, 6},
		"arg1": []float32{1, 2, 3, 4, 5, 6},
	}); !errors.Is(flatErr, litert.ErrInvalidArgument) {
		t.Fatalf("unshaped dynPool.Run with flat slices must require explicit shapes, got %v", flatErr)
	}

	// Concurrent dynPool.Do with varying shapes under -race.
	var wg sync.WaitGroup
	for g := range 4 {
		wg.Go(func() {
			rows := int32(2 + (g % 2))
			cols := int32(3)
			n := int(rows * cols)
			a := make([]float32, n)
			b := make([]float32, n)
			for i := range n {
				a[i] = float32(i)
				b[i] = float32(g + 1)
			}
			for range 5 {
				dErr := dynPool.Do(ctx, func(r *litert.Runner) error {
					if !r.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{rows, cols}) {
						return errors.New("unexpected resized output shape")
					}
					if wErr := r.Input(0).WriteSlice(a); wErr != nil {
						return wErr
					}
					if wErr := r.Input(1).WriteSlice(b); wErr != nil {
						return wErr
					}
					if rErr := r.Run(ctx); rErr != nil {
						return rErr
					}
					got, rdErr := r.Output(0).ReadSlice[float32]()
					if rdErr != nil {
						return rdErr
					}
					if len(got) != n || got[n-1] != float32(n-1+g+1) {
						return errors.New("value mismatch")
					}
					return nil
				}, litert.WithInputShape("arg0", rows, cols), litert.WithInputShape("arg1", rows, cols))
				if dErr != nil {
					t.Errorf("dynPool.Do worker %d failed: %v", g, dErr)
					return
				}
			}
		})
	}
	wg.Wait()

	// 6. Pre-shaped dynamic pool restores baseline shapes on Acquire after a differently-shaped Run.
	shapedPool, err := eng.NewRunnerPool(1,
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("shaped NewRunnerPool: %v", err)
	}
	defer func() { _ = shapedPool.Close() }()

	if !shapedPool.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 3}) {
		t.Fatalf("shapedPool.Signature() output shape = %v, want [2, 3]", shapedPool.Signature().Outputs()[0].Type.Shape)
	}
	bigA, _ := tensor.Zeros[float32](3, 4)
	bigB, _ := tensor.Zeros[float32](3, 4)
	if _, rErr := shapedPool.Run(ctx, litert.Inputs{"arg0": bigA, "arg1": bigB}); rErr != nil {
		t.Fatalf("shapedPool.Run [3,4]: %v", rErr)
	}
	leased, err := shapedPool.Acquire(ctx)
	if err != nil {
		t.Fatalf("shapedPool.Acquire after [3,4] Run: %v", err)
	}
	if !leased.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 3}) {
		shapedPool.Release(leased)
		t.Fatalf("shapedPool.Acquire did not restore baseline [2, 3], got %v", leased.Signature().Outputs()[0].Type.Shape)
	}
	shapedPool.Release(leased)

	// 7. *HostBuffer[T] accepted directly in Engine.Run and RunnerPool.Run Inputs.
	hb0, err := litert.AllocHostBuffer[float32](2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = hb0.Close() }()
	hb1, err := litert.AllocHostBuffer[float32](2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = hb1.Close() }()
	for i := range 6 {
		hb0.Data()[i] = float32(i)
		hb1.Data()[i] = 5
	}
	hbOut, err := eng.Run(ctx, litert.Inputs{"arg0": hb0, "arg1": hb1})
	if err != nil {
		t.Fatalf("Engine.Run with *HostBuffer: %v", err)
	}
	if vals, sErr := hbOut.FirstSlice[float32](); sErr != nil || len(vals) != 6 || vals[5] != 10 {
		t.Fatalf("Engine.Run *HostBuffer output = %v, %v", vals, sErr)
	}
	hbPoolOut, err := shapedPool.Run(ctx, litert.Inputs{"arg0": hb0, "arg1": hb1})
	if err != nil {
		t.Fatalf("RunnerPool.Run with *HostBuffer: %v", err)
	}
	if vals, sErr := hbPoolOut.FirstSlice[float32](); sErr != nil || len(vals) != 6 || vals[5] != 10 {
		t.Fatalf("RunnerPool.Run *HostBuffer output = %v, %v", vals, sErr)
	}
}

func TestLiveLowLevelAutoUpdateAllocationAndBorrowedBufferClosedGuard(t *testing.T) {
	requireLiveRuntime(t)
	ctx := context.Background()

	eng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	// ResizeInputNonStrict followed directly by CreateOutputBuffers (without explicit OutputLayouts)
	// must auto-propagate output allocation.
	if rErr := cm.ResizeInputNonStrict(0, 0, []int32{2, 4}); rErr != nil {
		t.Fatal(rErr)
	}
	if rErr := cm.ResizeInputNonStrict(0, 1, []int32{2, 4}); rErr != nil {
		t.Fatal(rErr)
	}
	inBufs, err := cm.CreateInputBuffers(0)
	if err != nil {
		t.Fatalf("CreateInputBuffers: %v", err)
	}
	outBufs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		for _, b := range inBufs {
			_ = b.Close()
		}
		t.Fatalf("CreateOutputBuffers after ResizeInputNonStrict: %v", err)
	}
	defer func() {
		for _, b := range inBufs {
			_ = b.Close()
		}
		for _, b := range outBufs {
			_ = b.Close()
		}
	}()
	if tt, ttErr := outBufs[0].TensorType(); ttErr != nil || !tt.Shape.Equal(tensor.Shape{2, 4}) {
		t.Fatalf("auto-allocated output buffer type = %+v, %v; want [2, 4]", tt, ttErr)
	}

	// Runner.Run must return ErrClosed if a borrowed buffer is closed before Run.
	r, err := litert.NewRunner(cm, 0, inBufs, outBufs)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Close() }()
	_ = inBufs[0].Close()
	if runErr := r.Run(ctx); !errors.Is(runErr, litert.ErrClosed) {
		t.Fatalf("Runner.Run with closed borrowed buffer: expected ErrClosed, got %v", runErr)
	}
}
