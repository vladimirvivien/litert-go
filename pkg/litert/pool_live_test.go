package litert_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestLiveRunWithOptions(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	runOpts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runOpts.Close() }()

	inData := make([]float32, 768)
	outData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}
	expected := float32(1.0 / math.Sqrt(768))

	// Engine.Run with WithRunOptions.
	inName := eng.DefaultSignature().InputNames()[0]
	out, err := eng.Run(ctx, litert.Inputs{inName: inData}, litert.WithRunOptions(runOpts))
	if err != nil {
		t.Fatalf("Engine.Run(WithRunOptions): %v", err)
	}
	res, err := out.FirstSlice[float32]()
	if err != nil || math.Abs(float64(res[0]-expected)) > 1e-4 {
		t.Fatalf("Engine.Run(WithRunOptions) got %v, err=%v", res[0], err)
	}

	// Runner.RunWithOptions and RunAsyncWithOptions (non-nil and nil options).
	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	if wErr := runner.Input(0).WriteSlice(inData); wErr != nil {
		t.Fatal(wErr)
	}
	for _, ro := range []*litert.Options{runOpts, nil} {
		if rErr := runner.RunWithOptions(ctx, ro); rErr != nil {
			t.Fatalf("runner.RunWithOptions(%v): %v", ro != nil, rErr)
		}
		if rdErr := runner.Output(0).ReadSliceInto(outData); rdErr != nil {
			t.Fatal(rdErr)
		}
		if math.Abs(float64(outData[0]-expected)) > 1e-4 {
			t.Fatalf("runner.RunWithOptions(%v) out[0]=%v, want ~%v", ro != nil, outData[0], expected)
		}

		isAsync, aErr := runner.RunAsyncWithOptions(ctx, ro)
		if aErr != nil {
			t.Fatalf("runner.RunAsyncWithOptions(%v): %v", ro != nil, aErr)
		}
		if isAsync {
			if wErr := runner.Output(0).Wait(-1); wErr != nil {
				t.Fatalf("Output.Wait: %v", wErr)
			}
		}
		if rdErr := runner.Output(0).ReadSliceInto(outData); rdErr != nil {
			t.Fatal(rdErr)
		}
		if math.Abs(float64(outData[0]-expected)) > 1e-4 {
			t.Fatalf("runner.RunAsyncWithOptions(%v) out[0]=%v, want ~%v", ro != nil, outData[0], expected)
		}
	}

	// CompiledModel.RunWithOptions & RunAsyncWithOptions.
	cm := eng.CompiledModel()
	inBufs := []*litert.TensorBuffer{runner.Input(0)}
	outBufs := []*litert.TensorBuffer{runner.Output(0)}
	if cErr := cm.RunWithOptions(ctx, 0, inBufs, outBufs, runOpts); cErr != nil {
		t.Fatalf("cm.RunWithOptions: %v", cErr)
	}
	if isAsync, cErr := cm.RunAsyncWithOptions(ctx, 0, inBufs, outBufs, nil); cErr != nil {
		t.Fatalf("cm.RunAsyncWithOptions(nil): %v", cErr)
	} else if isAsync {
		if wErr := outBufs[0].Wait(-1); wErr != nil {
			t.Fatal(wErr)
		}
	}

	// Verify 0 allocs/op on Runner.RunWithOptions.
	if wErr := runner.Input(0).WriteSlice(inData); wErr != nil {
		t.Fatal(wErr)
	}
	var allocErr error
	allocs := testing.AllocsPerRun(200, func() {
		allocErr = runner.RunWithOptions(ctx, runOpts)
	})
	if allocErr != nil {
		t.Fatalf("Runner.RunWithOptions alloc test: %v", allocErr)
	}
	if allocs != 0 {
		t.Fatalf("Runner.RunWithOptions allocated %.2f allocs/op, want 0", allocs)
	}
}

func TestLiveRunnerPoolConcurrentAndDynamic(t *testing.T) {
	requireLiveRuntime(t)

	var profBefore int
	if prof := litert.HandleProfile(); prof != nil {
		profBefore = prof.Count()
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = eng.Close()
		if prof := litert.HandleProfile(); prof != nil {
			if after := prof.Count(); after != profBefore {
				t.Fatalf("HandleProfile leaked handles after RunnerPool tests: before=%d after=%d", profBefore, after)
			}
		}
	}()

	pool, err := eng.NewRunnerPool(4,
		litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
	)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}

	// Verify Acquire/Release warm path is strictly 0 allocs/op.
	rWarm, err := pool.Acquire(ctx)
	if err != nil {
		t.Fatal(err)
	}
	pool.Release(rWarm)
	var acqErr error
	allocs := testing.AllocsPerRun(200, func() {
		var r *litert.Runner
		r, acqErr = pool.Acquire(ctx)
		if r != nil {
			pool.Release(r)
		}
	})
	if acqErr != nil {
		t.Fatalf("Acquire/Release alloc run: %v", acqErr)
	}
	if allocs != 0 {
		t.Fatalf("RunnerPool.Acquire/Release allocated %.2f allocs/op, want 0", allocs)
	}

	// 16 concurrent workers mixing Do, Acquire/Release, and RunnerPool.Run.
	runOpts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runOpts.Close() }()

	inName := eng.DefaultSignature().InputNames()[0]
	expected := float32(1.0 / math.Sqrt(768))
	var wg sync.WaitGroup
	for g := range 16 {
		wg.Go(func() {
			in := make([]float32, 768)
			out := make([]float32, 768)
			val := float32(g + 1)
			for i := range in {
				in[i] = val
			}
			for iter := range 15 {
				switch (g + iter) % 3 {
				case 0:
					if dErr := pool.Do(ctx, func(r *litert.Runner) error {
						if wErr := r.Input(0).WriteSlice(in); wErr != nil {
							return wErr
						}
						if runErr := r.Run(ctx); runErr != nil {
							return runErr
						}
						return r.Output(0).ReadSliceInto(out)
					}); dErr != nil {
						t.Errorf("worker %d Do[%d]: %v", g, iter, dErr)
						return
					}
				case 1:
					r, aErr := pool.Acquire(ctx)
					if aErr != nil {
						t.Errorf("worker %d Acquire[%d]: %v", g, iter, aErr)
						return
					}
					wErr := r.Input(0).WriteSlice(in)
					runErr := r.RunWithOptions(ctx, runOpts)
					rdErr := r.Output(0).ReadSliceInto(out)
					pool.Release(r)
					if wErr != nil || runErr != nil || rdErr != nil {
						t.Errorf("worker %d manual[%d]: w=%v r=%v rd=%v", g, iter, wErr, runErr, rdErr)
						return
					}
				default:
					resOut, rErr := pool.Run(ctx, litert.Inputs{inName: in}, litert.WithRunOptions(runOpts))
					if rErr != nil {
						t.Errorf("worker %d Run[%d]: %v", g, iter, rErr)
						return
					}
					sl, sErr := resOut.FirstSlice[float32]()
					if sErr != nil {
						t.Errorf("worker %d FirstSlice[%d]: %v", g, iter, sErr)
						return
					}
					copy(out, sl)
				}
				if math.Abs(float64(out[0]-expected)) > 1e-4 || math.Abs(float64(out[767]-expected)) > 1e-4 {
					t.Errorf("worker %d iter %d wrong L2 output: %v (want ~%v)", g, iter, out[0], expected)
					return
				}
			}
		})
	}
	wg.Wait()

	// Saturation timeout test.
	held := make([]*litert.Runner, 0, pool.Size())
	for range pool.Size() {
		r, aErr := pool.Acquire(ctx)
		if aErr != nil {
			t.Fatal(aErr)
		}
		held = append(held, r)
	}
	toCtx, cancel := context.WithTimeout(ctx, 25*time.Millisecond)
	_, satErr := pool.Acquire(toCtx)
	cancel()
	if !errors.Is(satErr, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded on saturated live pool, got %v", satErr)
	}

	// Mid-flight Close waits until all leased runners return.
	closedCh := make(chan error, 1)
	go func() {
		closedCh <- pool.Close()
	}()
	time.Sleep(25 * time.Millisecond)
	select {
	case early := <-closedCh:
		t.Fatalf("pool.Close finished while runners held: %v", early)
	default:
	}
	for _, r := range held {
		pool.Release(r)
	}
	if closeErr := <-closedCh; closeErr != nil {
		t.Fatalf("pool.Close: %v", closeErr)
	}

	// Dynamic model pool concurrent shape-switching stress under -race.
	dynEng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dynEng.Close() }()

	dynPool, err := dynEng.NewRunnerPool(3)
	if err != nil {
		t.Fatalf("dynEng.NewRunnerPool: %v", err)
	}
	if _, aErr := dynPool.Acquire(ctx); !errors.Is(aErr, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument acquiring unshaped dynamic pool, got %v", aErr)
	}

	var dynWG sync.WaitGroup
	shapes := []tensor.Shape{{2, 3}, {4, 5}, {3, 2}}
	for g := range 8 {
		dynWG.Go(func() {
			for iter := range 6 {
				sh := shapes[(g+iter)%len(shapes)]
				n, _ := sh.NumElements()
				tA, _ := tensor.Zeros[float32](sh...)
				tB, _ := tensor.Zeros[float32](sh...)
				for k := range n {
					tA.Data[k] = float32(g + k)
					tB.Data[k] = float32(iter * 10)
				}
				dOut, dErr := dynPool.Run(ctx, litert.Inputs{"arg0": tA, "arg1": tB})
				if dErr != nil {
					t.Errorf("dyn worker %d iter %d (%v): %v", g, iter, sh, dErr)
					return
				}
				resTen, rtErr := dOut.FirstTensor[float32]()
				if rtErr != nil || !resTen.Shape.Equal(sh) || resTen.Data[n-1] != tA.Data[n-1]+tB.Data[n-1] {
					t.Errorf("dyn worker %d iter %d unexpected result shape=%v err=%v", g, iter, resTen.Shape, rtErr)
					return
				}
			}
		})
	}
	dynWG.Wait()
	if err = dynPool.Close(); err != nil {
		t.Fatalf("dynPool.Close: %v", err)
	}
	runtime.GC()
}

func BenchmarkRunnerPool(b *testing.B) {
	if os.Getenv("LITERT_LIB") == "" {
		b.Skip("set LITERT_LIB to run live benchmarks")
	}
	if err := litert.Init(""); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	eng, err := litert.Open(ctx, filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite"),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}

	for _, workers := range []int{1, 2, 4, 8} {
		b.Run(fmt.Sprintf("Workers_%d", workers), func(b *testing.B) {
			pool, pErr := eng.NewRunnerPool(workers,
				litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
			)
			if pErr != nil {
				b.Fatal(pErr)
			}
			defer func() { _ = pool.Close() }()

			outBufs := make([][]float32, workers)
			for i := range workers {
				outBufs[i] = make([]float32, 768)
			}

			var remaining atomic.Int64
			remaining.Store(int64(b.N))
			b.ReportAllocs()
			b.ResetTimer()

			var wg sync.WaitGroup
			for w := range workers {
				outData := outBufs[w]
				wg.Go(func() {
					for remaining.Add(-1) >= 0 {
						r, aErr := pool.Acquire(ctx)
						if aErr != nil {
							b.Error(aErr)
							return
						}
						if wErr := r.Input(0).WriteSlice(inData); wErr != nil {
							pool.Release(r)
							b.Error(wErr)
							return
						}
						if runErr := r.Run(ctx); runErr != nil {
							pool.Release(r)
							b.Error(runErr)
							return
						}
						if rdErr := r.Output(0).ReadSliceInto(outData); rdErr != nil {
							pool.Release(r)
							b.Error(rdErr)
							return
						}
						pool.Release(r)
					}
				})
			}
			wg.Wait()
		})
	}
}

func TestLiveOpenFD(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("POSIX FD loading unsupported on Windows")
	}
	requireLiveRuntime(t)

	f, err := os.Open(testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		t.Fatal(err)
	}

	ctx := context.Background()
	eng, err := litert.OpenFD(ctx, int(f.Fd()), 0, uint64(info.Size()),
		litert.WithLogSeverity(litert.LogWarning),
	)
	_ = f.Close()
	if err != nil {
		t.Fatalf("OpenFD: %v", err)
	}
	defer func() { _ = eng.Close() }()

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}
	expected := float32(1.0 / math.Sqrt(768))

	inName := eng.DefaultSignature().InputNames()[0]
	out, err := eng.Run(ctx, litert.Inputs{inName: inData})
	if err != nil {
		t.Fatalf("OpenFD Engine.Run: %v", err)
	}
	res, err := out.FirstSlice[float32]()
	if err != nil || math.Abs(float64(res[0]-expected)) > 1e-4 {
		t.Fatalf("OpenFD output=%v, err=%v (want ~%v)", res, err, expected)
	}
	if _, aErr := eng.AssociatedFile("labels.txt"); !errors.Is(aErr, litert.ErrUnsupported) {
		t.Fatalf("OpenFD AssociatedFile: want ErrUnsupported, got %v", aErr)
	}
}

func TestLiveConcurrentRunnerPoolCreation(t *testing.T) {
	requireLiveRuntime(t)

	var profBefore int
	if prof := litert.HandleProfile(); prof != nil {
		profBefore = prof.Count()
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = eng.Close()
		if prof := litert.HandleProfile(); prof != nil {
			if after := prof.Count(); after != profBefore {
				t.Fatalf("HandleProfile leaked handles after concurrent pool creation: before=%d after=%d", profBefore, after)
			}
		}
	}()

	inName := eng.DefaultSignature().InputNames()[0]
	expected := float32(1.0 / math.Sqrt(768))

	var wg sync.WaitGroup
	for g := range 6 {
		wg.Go(func() {
			pool, pErr := eng.NewRunnerPool(2,
				litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
			)
			if pErr != nil {
				t.Errorf("goroutine %d NewRunnerPool: %v", g, pErr)
				return
			}
			in := make([]float32, 768)
			for i := range in {
				in[i] = float32(g + 1)
			}
			out, rErr := pool.Run(ctx, litert.Inputs{inName: in})
			if rErr != nil {
				_ = pool.Close()
				t.Errorf("goroutine %d pool.Run: %v", g, rErr)
				return
			}
			sl, sErr := out.FirstSlice[float32]()
			if sErr != nil || math.Abs(float64(sl[0]-expected)) > 1e-4 {
				_ = pool.Close()
				t.Errorf("goroutine %d output=%v err=%v want~%v", g, sl, sErr, expected)
				return
			}
			if cErr := pool.Close(); cErr != nil {
				t.Errorf("goroutine %d pool.Close: %v", g, cErr)
			}
		})
	}
	wg.Wait()
	runtime.GC()
}

func TestLiveCPUOptionsEffective(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	modelPath := testdataPath(t, "simple_l2_norm.tflite")

	engDel, err := litert.Open(ctx, modelPath,
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{
			KernelMode: litert.KernelDelegate,
			NumThreads: 2,
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open(KernelDelegate): %v", err)
	}
	defer func() { _ = engDel.Close() }()

	engBuiltin, err := litert.Open(ctx, modelPath,
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{
			KernelMode: litert.KernelBuiltin,
			NumThreads: 1,
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open(KernelBuiltin): %v", err)
	}
	defer func() { _ = engBuiltin.Close() }()

	dmDel, err := engDel.CompiledModel().DelegationMetrics()
	if err != nil {
		t.Fatalf("DelegationMetrics(KernelDelegate): %v", err)
	}
	dmBuiltin, err := engBuiltin.CompiledModel().DelegationMetrics()
	if err != nil {
		t.Fatalf("DelegationMetrics(KernelBuiltin): %v", err)
	}

	hasCPUAccel := func(dm litert.DelegationMetrics) bool {
		for _, a := range dm.Accelerators {
			if a.HardwareType == litert.AccelCPU {
				return true
			}
		}
		return false
	}
	t.Logf("KernelDelegate metrics=%+v; KernelBuiltin metrics=%+v", dmDel, dmBuiltin)
	if !hasCPUAccel(dmDel) {
		t.Fatalf("expected CPU accelerator registered under KernelDelegate, got %+v", dmDel)
	}
	if len(dmBuiltin.Accelerators) != 0 {
		t.Fatalf("expected no accelerators under KernelBuiltin, got %+v", dmBuiltin)
	}

	inName := engDel.DefaultSignature().InputNames()[0]
	in := make([]float32, 768)
	for i := range in {
		in[i] = 2.0
	}
	outDel, err := engDel.Run(ctx, litert.Inputs{inName: in})
	if err != nil {
		t.Fatalf("Run(KernelDelegate): %v", err)
	}
	outBuiltin, err := engBuiltin.Run(ctx, litert.Inputs{inName: in})
	if err != nil {
		t.Fatalf("Run(KernelBuiltin): %v", err)
	}
	sDel, err := outDel.FirstSlice[float32]()
	if err != nil {
		t.Fatal(err)
	}
	sBuiltin, err := outBuiltin.FirstSlice[float32]()
	if err != nil {
		t.Fatal(err)
	}
	for i := range min(len(sDel), len(sBuiltin)) {
		if math.Abs(float64(sDel[i]-sBuiltin[i])) > 1e-4 {
			t.Fatalf("mismatch at %d: delegate=%v builtin=%v", i, sDel[i], sBuiltin[i])
		}
	}
}

func TestLiveSelectedSignaturesAndCompilerOptions(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	revPath := testdataPath(t, "reverse_signature_model.tflite")

	probe, err := litert.Open(ctx, revPath, litert.WithLogSeverity(litert.LogWarning))
	if err != nil {
		t.Fatalf("probe Open(%s): %v", revPath, err)
	}
	sigs := probe.Signatures()
	if len(sigs) == 0 {
		_ = probe.Close()
		t.Fatal("expected at least one signature on reverse_signature_model.tflite")
	}
	sigKey := sigs[0].Key()
	_ = probe.Close()

	engSel, err := litert.Open(ctx, revPath,
		litert.WithRuntimeOptions(litert.RuntimeOptions{
			SelectedSignatures: []string{sigKey},
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open with SelectedSignatures(%q): %v", sigKey, err)
	}
	_ = engSel.Close()

	engComp, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"),
		litert.WithCompilerOptions(litert.CompilerOptions{
			PartitionStrategy:        new(litert.PartitionStrategyAcyclic),
			RejectPartialCompilation: new(true),
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open with CompilerOptions: %v", err)
	}
	defer func() { _ = engComp.Close() }()

	inName := engComp.DefaultSignature().InputNames()[0]
	in := make([]float32, 768)
	for i := range in {
		in[i] = 2.0
	}
	out, err := engComp.Run(ctx, litert.Inputs{inName: in})
	if err != nil {
		t.Fatalf("Run with CompilerOptions: %v", err)
	}
	res, err := out.FirstSlice[float32]()
	expected := float32(1.0 / math.Sqrt(768))
	if err != nil || math.Abs(float64(res[0]-expected)) > 1e-4 {
		t.Fatalf("output=%v err=%v want~%v", res, err, expected)
	}
}
