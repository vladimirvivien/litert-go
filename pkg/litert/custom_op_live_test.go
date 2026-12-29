package litert

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/loader"
)

type addCustomOpKernel struct {
	initCalls   atomic.Int32
	layoutCalls atomic.Int32
	runCalls    atomic.Int32
	closeCalls  atomic.Int32
}

func (k *addCustomOpKernel) Init(_ []byte) error {
	k.initCalls.Add(1)
	return nil
}

func (k *addCustomOpKernel) OutputLayouts(inputs []Layout) ([]Layout, error) {
	k.layoutCalls.Add(1)
	if len(inputs) != 2 {
		return nil, fmt.Errorf("%w: expected 2 inputs, got %d", ErrInvalidArgument, len(inputs))
	}
	return []Layout{inputs[0].Clone()}, nil
}

func (k *addCustomOpKernel) Run(inputs, outputs []*TensorBuffer) error {
	k.runCalls.Add(1)
	if len(inputs) != 2 || len(outputs) != 1 {
		return fmt.Errorf("%w: expected 2 inputs and 1 output", ErrInvalidArgument)
	}
	a, err := inputs[0].ReadSlice[float32]()
	if err != nil {
		return err
	}
	b, err := inputs[1].ReadSlice[float32]()
	if err != nil {
		return err
	}
	if len(a) != len(b) {
		return fmt.Errorf("%w: mismatched input lengths %d vs %d", ErrInvalidArgument, len(a), len(b))
	}
	return outputs[0].ViewWrite(func(dst []float32) error {
		if len(dst) != len(a) {
			return fmt.Errorf("%w: output length %d != %d", ErrInvalidArgument, len(dst), len(a))
		}
		for i := range a {
			dst[i] = a[i] + b[i]
		}
		return nil
	})
}

func (k *addCustomOpKernel) Close() error {
	k.closeCalls.Add(1)
	return nil
}

func TestLiveCustomOpKernelLowLevelAndGCChurn(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live custom op tests")
	}
	if err := Init(libDir); err != nil {
		t.Fatalf("Init(%q): %v", libDir, err)
	}
	regBefore := customOpEntryCount()
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}
	t.Cleanup(func() {
		if after := customOpEntryCount(); after != regBefore {
			t.Errorf("custom op registry leak: before=%d after=%d", regBefore, after)
		}
	})

	modelPath := filepath.Join("..", "..", "testdata", "simple_model_custom_op.tflite")

	env, err := NewEnvironment()
	if err != nil {
		t.Fatalf("NewEnvironment: %v", err)
	}
	defer func() { _ = env.Close() }()

	model, err := OpenModelFromFile(env, modelPath)
	if err != nil {
		t.Fatalf("OpenModelFromFile: %v", err)
	}
	defer func() { _ = model.Close() }()

	kernel := &addCustomOpKernel{}
	opts, err := NewOptions(AccelCPU)
	if err != nil {
		t.Fatalf("NewOptions: %v", err)
	}
	if addErr := opts.AddCustomOpKernel("MyCustomOp", 1, kernel); addErr != nil {
		_ = opts.Close()
		t.Fatalf("AddCustomOpKernel: %v", addErr)
	}

	cm, err := Compile(env, model, opts)
	// Close Options immediately before running to verify CompiledModel retains pin & registry entry.
	if cErr := opts.Close(); cErr != nil {
		_ = cm.Close()
		t.Fatalf("opts.Close: %v", cErr)
	}
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}

	sig := cm.DefaultSignature()
	if sig == nil || len(sig.Inputs()) != 2 || len(sig.Outputs()) != 1 {
		_ = cm.Close()
		t.Fatalf("unexpected custom op signature: %+v", sig)
	}
	in0Type := sig.Inputs()[0].Type
	n, ok := in0Type.NumElements()
	if !ok || n <= 0 {
		_ = cm.Close()
		t.Fatalf("unexpected input tensor type: %s", in0Type)
	}

	inBufs, err := cm.CreateInputBuffers(sig.Index())
	if err != nil {
		_ = cm.Close()
		t.Fatalf("CreateInputBuffers: %v", err)
	}
	outBufs, err := cm.CreateOutputBuffers(sig.Index())
	if err != nil {
		for _, b := range inBufs {
			_ = b.Close()
		}
		_ = cm.Close()
		t.Fatalf("CreateOutputBuffers: %v", err)
	}

	a := make([]float32, n)
	b := make([]float32, n)
	for i := range n {
		a[i] = float32(i + 1)
		b[i] = float32((i + 1) * 10)
	}
	if wErr := inBufs[0].WriteSlice(a); wErr != nil {
		t.Fatalf("WriteSlice(0): %v", wErr)
	}
	if wErr := inBufs[1].WriteSlice(b); wErr != nil {
		t.Fatalf("WriteSlice(1): %v", wErr)
	}

	// Force GC churn across repeated invocations.
	for iter := range 5 {
		runtime.GC()
		if rErr := cm.Run(t.Context(), sig.Index(), inBufs, outBufs); rErr != nil {
			t.Fatalf("cm.Run iter %d: %v", iter, rErr)
		}
		runtime.GC()
		got, rErr := outBufs[0].ReadSlice[float32]()
		if rErr != nil {
			t.Fatalf("ReadSlice iter %d: %v", iter, rErr)
		}
		for i := range n {
			want := a[i] + b[i]
			if math.Abs(float64(got[i]-want)) > 1e-5 {
				t.Fatalf("iter %d out[%d] = %v, want %v", iter, i, got[i], want)
			}
		}
	}

	for _, buf := range inBufs {
		_ = buf.Close()
	}
	for _, buf := range outBufs {
		_ = buf.Close()
	}
	if cErr := cm.Close(); cErr != nil {
		t.Fatalf("cm.Close: %v", cErr)
	}
	runtime.GC()

	if kernel.initCalls.Load() == 0 || kernel.layoutCalls.Load() == 0 || kernel.runCalls.Load() != 5 || kernel.closeCalls.Load() == 0 {
		t.Fatalf("unexpected callback counts: init=%d layout=%d run=%d close=%d",
			kernel.initCalls.Load(), kernel.layoutCalls.Load(), kernel.runCalls.Load(), kernel.closeCalls.Load())
	}
}

func TestLiveCustomOpKernelHighLevelAndRunnerPool(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live custom op tests")
	}
	if err := Init(libDir); err != nil {
		t.Fatalf("Init(%q): %v", libDir, err)
	}
	regBefore := customOpEntryCount()
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}
	t.Cleanup(func() {
		if after := customOpEntryCount(); after != regBefore {
			t.Errorf("custom op registry leak: before=%d after=%d", regBefore, after)
		}
	})

	modelPath := filepath.Join("..", "..", "testdata", "simple_model_custom_op.tflite")
	kernel := &addCustomOpKernel{}

	eng, err := Open(t.Context(), modelPath,
		WithLibDir(libDir),
		WithCustomOpKernel("MyCustomOp", 1, kernel),
	)
	if err != nil {
		t.Fatalf("Open with custom op: %v", err)
	}
	defer func() { _ = eng.Close() }()

	sig := eng.DefaultSignature()
	inNames := sig.InputNames()
	n, _ := sig.Inputs()[0].Type.NumElements()
	in0 := make([]float32, n)
	in1 := make([]float32, n)
	for i := range n {
		in0[i] = float32(i) + 0.5
		in1[i] = 2.0
	}

	pool, err := eng.NewRunnerPool(2)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 8 {
		wg.Go(func() {
			runtime.GC()
			out, rErr := pool.Run(t.Context(), Inputs{inNames[0]: in0, inNames[1]: in1})
			if rErr != nil {
				errs <- rErr
				return
			}
			got, sErr := out.FirstSlice[float32]()
			if sErr != nil {
				errs <- sErr
				return
			}
			for i := range n {
				want := in0[i] + in1[i]
				if math.Abs(float64(got[i]-want)) > 1e-5 {
					errs <- fmt.Errorf("out[%d] = %v, want %v", i, got[i], want)
					return
				}
			}
		})
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}
}
