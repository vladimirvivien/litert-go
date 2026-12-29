package battery_test

import (
	"context"
	"fmt"
	"math"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func TestBatteryV06ConcurrencyFallbackAndCPUKernelModes(t *testing.T) {
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	ctx := context.Background()
	modelPath := testdataFixture(t, "simple_l2_norm.tflite")
	expected := float32(1.0 / math.Sqrt(768))
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}

	checkL2Norm := func(name string, out *litert.Outputs, runErr error) error {
		if runErr != nil {
			return fmt.Errorf("%s run failed: %w", name, runErr)
		}
		res, sliceErr := out.FirstSlice[float32]()
		if sliceErr != nil {
			return fmt.Errorf("%s FirstSlice: %w", name, sliceErr)
		}
		if len(res) != 768 || math.Abs(float64(res[0]-expected)) > 1e-4 {
			return fmt.Errorf("%s got len=%d first=%v, want ~%v", name, len(res), res[0], expected)
		}
		return nil
	}

	// 1. Concurrent Engine.NewRunnerPool creation and inference under -race.
	eng, err := litert.Open(ctx, modelPath, litert.WithLibDir(libDir))
	if err != nil {
		t.Fatalf("litert.Open: %v", err)
	}
	inName := eng.DefaultSignature().InputNames()[0]

	const goroutines = 4
	poolErrs := make(chan error, goroutines)
	var poolWG sync.WaitGroup
	for g := range goroutines {
		poolWG.Add(1)
		go func(id int) {
			defer poolWG.Done()
			pool, pErr := eng.NewRunnerPool(2,
				litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
			)
			if pErr != nil {
				poolErrs <- fmt.Errorf("pool %d NewRunnerPool: %w", id, pErr)
				return
			}
			defer func() { _ = pool.Close() }()

			out, rErr := pool.Run(ctx, litert.Inputs{inName: inData})
			if cErr := checkL2Norm(fmt.Sprintf("pool %d", id), out, rErr); cErr != nil {
				poolErrs <- cErr
			}
		}(g)
	}
	poolWG.Wait()
	close(poolErrs)
	for e := range poolErrs {
		t.Error(e)
	}
	if closeErr := eng.Close(); closeErr != nil {
		t.Fatalf("eng.Close: %v", closeErr)
	}

	// 2. Concurrent litert.Compile sharing one *litert.Model under -race.
	env, err := litert.NewEnvironment()
	if err != nil {
		t.Fatalf("litert.NewEnvironment: %v", err)
	}
	defer func() { _ = env.Close() }()

	model, err := litert.OpenModelFromFile(env, modelPath)
	if err != nil {
		t.Fatalf("litert.OpenModelFromFile: %v", err)
	}
	defer func() { _ = model.Close() }()

	compErrs := make(chan error, goroutines)
	var compWG sync.WaitGroup
	for g := range goroutines {
		compWG.Add(1)
		go func(id int) {
			defer compWG.Done()
			opts, oErr := litert.NewOptions(litert.AccelCPU)
			if oErr != nil {
				compErrs <- fmt.Errorf("compile %d NewOptions: %w", id, oErr)
				return
			}
			defer func() { _ = opts.Close() }()

			cm, cErr := litert.Compile(env, model, opts)
			if cErr != nil {
				compErrs <- fmt.Errorf("compile %d Compile: %w", id, cErr)
				return
			}
			defer func() { _ = cm.Close() }()

			inBufs, iErr := cm.CreateInputBuffers(0)
			if iErr != nil {
				compErrs <- fmt.Errorf("compile %d CreateInputBuffers: %w", id, iErr)
				return
			}
			defer func() {
				for _, b := range inBufs {
					_ = b.Close()
				}
			}()

			outBufs, outErr := cm.CreateOutputBuffers(0)
			if outErr != nil {
				compErrs <- fmt.Errorf("compile %d CreateOutputBuffers: %w", id, outErr)
				return
			}
			defer func() {
				for _, b := range outBufs {
					_ = b.Close()
				}
			}()

			if wErr := inBufs[0].WriteSlice(inData); wErr != nil {
				compErrs <- fmt.Errorf("compile %d WriteSlice: %w", id, wErr)
				return
			}
			if rErr := cm.Run(ctx, 0, inBufs, outBufs); rErr != nil {
				compErrs <- fmt.Errorf("compile %d Run: %w", id, rErr)
				return
			}
			res, sErr := outBufs[0].ReadSlice[float32]()
			if sErr != nil {
				compErrs <- fmt.Errorf("compile %d ReadSlice: %w", id, sErr)
				return
			}
			if len(res) != 768 || math.Abs(float64(res[0]-expected)) > 1e-4 {
				compErrs <- fmt.Errorf("compile %d got len=%d first=%v, want ~%v", id, len(res), res[0], expected)
			}
		}(g)
	}
	compWG.Wait()
	close(compErrs)
	for e := range compErrs {
		t.Error(e)
	}

	// 3. GPU|CPU accelerator preference (GPU or transparent CPU fallback).
	gpuEng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelGPU|litert.AccelCPU),
	)
	if err != nil {
		t.Fatalf("litert.Open GPU|CPU: %v", err)
	}
	defer func() { _ = gpuEng.Close() }()
	gpuOut, gpuErr := gpuEng.Run(ctx, litert.Inputs{inName: inData})
	if cErr := checkL2Norm("GPU|CPU", gpuOut, gpuErr); cErr != nil {
		t.Fatal(cErr)
	}

	// 4. CPU kernel modes: KernelDelegate and KernelBuiltin.
	for _, mode := range []litert.CPUKernelMode{litert.KernelDelegate, litert.KernelBuiltin} {
		modeEng, mErr := litert.Open(ctx, modelPath,
			litert.WithLibDir(libDir),
			litert.WithAccelerator(litert.AccelCPU),
			litert.WithCPUOptions(litert.CPUOptions{KernelMode: mode}),
		)
		if mErr != nil {
			t.Fatalf("litert.Open KernelMode=%q: %v", mode, mErr)
		}
		out, rErr := modeEng.Run(ctx, litert.Inputs{inName: inData})
		closeErr := modeEng.Close()
		if cErr := checkL2Norm("KernelMode="+string(mode), out, rErr); cErr != nil {
			t.Fatal(cErr)
		}
		if closeErr != nil {
			t.Fatalf("modeEng.Close(%q): %v", mode, closeErr)
		}
	}
}

type batteryAddKernel struct{}

func (batteryAddKernel) Init([]byte) error { return nil }
func (batteryAddKernel) OutputLayouts(inputs []litert.Layout) ([]litert.Layout, error) {
	return []litert.Layout{inputs[0].Clone()}, nil
}
func (batteryAddKernel) Run(inputs, outputs []*litert.TensorBuffer) error {
	a, err := inputs[0].ReadSlice[float32]()
	if err != nil {
		return err
	}
	b, err := inputs[1].ReadSlice[float32]()
	if err != nil {
		return err
	}
	return outputs[0].ViewWrite(func(dst []float32) error {
		for i := range a {
			dst[i] = a[i] + b[i]
		}
		return nil
	})
}
func (batteryAddKernel) Close() error { return nil }

func TestBatteryV06CustomOpConcurrencyAndChaining(t *testing.T) {
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	ctx := context.Background()
	customPath := testdataFixture(t, "simple_model_custom_op.tflite")
	eng, err := litert.Open(ctx, customPath,
		litert.WithLibDir(libDir),
		litert.WithCustomOpKernel("MyCustomOp", 1, batteryAddKernel{}),
	)
	if err != nil {
		t.Fatalf("litert.Open custom op: %v", err)
	}
	defer func() { _ = eng.Close() }()

	pool, err := eng.NewRunnerPool(2)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	sig := eng.DefaultSignature()
	names := sig.InputNames()
	n, _ := sig.Inputs()[0].Type.NumElements()
	in0 := make([]float32, n)
	in1 := make([]float32, n)
	for i := range n {
		in0[i] = float32(i)
		in1[i] = 5.0
	}

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for w := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for range 4 {
				out, rErr := pool.Run(ctx, litert.Inputs{names[0]: in0, names[1]: in1})
				if rErr != nil {
					errs <- fmt.Errorf("worker %d: %w", id, rErr)
					return
				}
				got, sErr := out.FirstSlice[float32]()
				if sErr != nil || len(got) != n || math.Abs(float64(got[0]-5.0)) > 1e-5 {
					errs <- fmt.Errorf("worker %d bad output: len=%d err=%v", id, len(got), sErr)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}

	// Verify CopyBuffer + HostMemoryAddr + Offset on managed host buffers.
	env := eng.Environment()
	tt := litert.TensorType{ElementType: litert.ElementFloat32, Shape: sig.Inputs()[0].Type.Shape}
	src, err := litert.NewManagedBuffer(env, litert.BufferHostMemory, tt, uint64(n*4))
	if err != nil {
		t.Fatalf("NewManagedBuffer src: %v", err)
	}
	defer func() { _ = src.Close() }()
	dst, err := litert.NewManagedBuffer(env, litert.BufferHostMemory, tt, uint64(n*4))
	if err != nil {
		t.Fatalf("NewManagedBuffer dst: %v", err)
	}
	defer func() { _ = dst.Close() }()
	if wErr := src.WriteSlice(in0); wErr != nil {
		t.Fatalf("src.WriteSlice: %v", wErr)
	}
	if cErr := litert.CopyBuffer(dst, src); cErr != nil {
		t.Fatalf("CopyBuffer: %v", cErr)
	}
	if addr, aErr := dst.HostMemoryAddr(); aErr != nil || addr == 0 {
		t.Fatalf("dst.HostMemoryAddr = (%#x, %v)", addr, aErr)
	}
	if off, oErr := dst.Offset(); oErr != nil || off != 0 {
		t.Fatalf("dst.Offset = (%d, %v)", off, oErr)
	}
}
