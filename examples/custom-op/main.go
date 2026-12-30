// Command custom-op registers a Go-backed litert.CustomOpKernel ("MyCustomOp"
// v1) without CGO and executes testdata/simple_model_custom_op.tflite through
// both Engine.Run and a concurrent RunnerPool.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"sync"
	"sync/atomic"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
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

func (k *addCustomOpKernel) OutputLayouts(inputs []litert.Layout) ([]litert.Layout, error) {
	k.layoutCalls.Add(1)
	if len(inputs) != 2 {
		return nil, fmt.Errorf("%w: expected 2 inputs, got %d", litert.ErrInvalidArgument, len(inputs))
	}
	return []litert.Layout{inputs[0].Clone()}, nil
}

func (k *addCustomOpKernel) Run(inputs, outputs []*litert.TensorBuffer) error {
	k.runCalls.Add(1)
	if len(inputs) != 2 || len(outputs) != 1 {
		return fmt.Errorf("%w: expected 2 inputs and 1 output", litert.ErrInvalidArgument)
	}
	// TensorBuffer arguments passed to Run are borrowed views valid strictly
	// for the duration of this call.
	a, err := inputs[0].ReadSlice[float32]()
	if err != nil {
		return err
	}
	b, err := inputs[1].ReadSlice[float32]()
	if err != nil {
		return err
	}
	if len(a) != len(b) {
		return fmt.Errorf("%w: input length mismatch %d != %d", litert.ErrInvalidArgument, len(a), len(b))
	}
	return outputs[0].ViewWrite(func(dst []float32) error {
		if len(dst) != len(a) {
			return fmt.Errorf("%w: output length %d != %d", litert.ErrInvalidArgument, len(dst), len(a))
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

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "custom-op: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_model_custom_op.tflite", "path to custom-op .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	poolSize := flag.Int("pool", 2, "concurrent RunnerPool size")
	flag.Parse()

	if *poolSize <= 0 {
		return fmt.Errorf("-pool must be positive, got %d", *poolSize)
	}

	ctx := context.Background()
	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
	}

	kernel := &addCustomOpKernel{}
	res, err := executeCustomOp(ctx, dir, *modelPath, *poolSize, kernel)
	if err != nil {
		return err
	}

	fmt.Printf("Model: %s (op=MyCustomOp v1, pool=%d)\n", *modelPath, *poolSize)
	fmt.Printf("Inputs: arg0=%v arg1=%v\n", res.in0, res.in1)
	fmt.Printf("Engine.Run output: %v\n", res.directOut)
	fmt.Printf("RunnerPool (%d concurrent runs): verified\n", res.poolRuns)
	fmt.Printf("Callbacks: Init=%d OutputLayouts=%d Run=%d Close=%d\n",
		kernel.initCalls.Load(), kernel.layoutCalls.Load(), kernel.runCalls.Load(), kernel.closeCalls.Load())
	return nil
}

type customOpResult struct {
	in0       []float32
	in1       []float32
	directOut []float32
	poolRuns  int
}

func executeCustomOp(ctx context.Context, libDir, modelPath string, poolSize int, kernel *addCustomOpKernel) (customOpResult, error) {
	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithCustomOpKernel("MyCustomOp", 1, kernel),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return customOpResult{}, err
	}

	sig := eng.DefaultSignature()
	inNames := sig.InputNames()
	if len(inNames) != 2 {
		_ = eng.Close()
		return customOpResult{}, fmt.Errorf("expected 2 inputs, got %d", len(inNames))
	}
	n, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || n <= 0 {
		_ = eng.Close()
		return customOpResult{}, fmt.Errorf("expected static input shape, got %s", sig.Inputs()[0].Type)
	}

	in0 := make([]float32, n)
	in1 := make([]float32, n)
	for i := range n {
		in0[i] = float32(i + 1)
		in1[i] = float32((i + 1) * 10)
	}

	out, err := eng.Run(ctx, litert.Inputs{inNames[0]: in0, inNames[1]: in1})
	if err != nil {
		_ = eng.Close()
		return customOpResult{}, fmt.Errorf("Engine.Run: %w", err)
	}
	directOut, err := out.FirstSlice[float32]()
	if err != nil {
		_ = eng.Close()
		return customOpResult{}, err
	}
	if vErr := verifySum(directOut, in0, in1); vErr != nil {
		_ = eng.Close()
		return customOpResult{}, vErr
	}

	pool, err := eng.NewRunnerPool(poolSize)
	if err != nil {
		_ = eng.Close()
		return customOpResult{}, fmt.Errorf("NewRunnerPool: %w", err)
	}

	const poolRuns = 4
	var wg sync.WaitGroup
	errs := make(chan error, poolRuns)
	for range poolRuns {
		wg.Go(func() {
			pOut, rErr := pool.Run(ctx, litert.Inputs{inNames[0]: in0, inNames[1]: in1})
			if rErr != nil {
				errs <- rErr
				return
			}
			got, sErr := pOut.FirstSlice[float32]()
			if sErr != nil {
				errs <- sErr
				return
			}
			if vErr := verifySum(got, in0, in1); vErr != nil {
				errs <- vErr
			}
		})
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		_ = pool.Close()
		_ = eng.Close()
		return customOpResult{}, e
	}

	if cErr := pool.Close(); cErr != nil {
		_ = eng.Close()
		return customOpResult{}, cErr
	}
	if cErr := eng.Close(); cErr != nil {
		return customOpResult{}, cErr
	}
	return customOpResult{
		in0:       in0,
		in1:       in1,
		directOut: directOut,
		poolRuns:  poolRuns,
	}, nil
}

func verifySum(got, a, b []float32) error {
	if len(got) != len(a) {
		return fmt.Errorf("output length %d != %d", len(got), len(a))
	}
	for i := range a {
		want := a[i] + b[i]
		if math.Abs(float64(got[i]-want)) > 1e-5 {
			return fmt.Errorf("output[%d] = %v, want %v", i, got[i], want)
		}
	}
	return nil
}
