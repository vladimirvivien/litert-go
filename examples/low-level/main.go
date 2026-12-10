// Command low-level drives Environment, Model, Options, CompiledModel,
// TensorBuffer zero-copy views, dynamic shape resizing, and RunAsync directly.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"slices"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// main executes the low-level CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "low-level: %v\n", err)
		os.Exit(1)
	}
}

// run exercises the explicit low-level LiteRT lifecycle: runtime loading,
// Environment, Model, Options, CompiledModel compilation, dynamic shape
// resizing, ViewWrite/ViewRead buffer mapping, RunAsync execution, and LIFO
// resource teardown.
func run() error {
	modelPath := flag.String("model", "testdata/simple_add_dynamic_shape.tflite", "path to float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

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
	if initErr := litert.Init(dir); initErr != nil {
		return initErr
	}

	env, err := litert.NewEnvironment(
		litert.EnvIntOption(litert.EnvMinLoggerSeverity, int64(litert.LogWarning)),
	)
	if err != nil {
		return err
	}
	defer func() { _ = env.Close() }()

	model, err := litert.OpenModelFromFile(env, *modelPath)
	if err != nil {
		return err
	}
	defer func() { _ = model.Close() }()

	opts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		return err
	}
	if addErr := opts.AddCPUOptions(litert.CPUOptions{NumThreads: 2}); addErr != nil {
		_ = opts.Close()
		return addErr
	}

	cm, compileErr := litert.Compile(env, model, opts)
	_ = opts.Close()
	if compileErr != nil {
		return compileErr
	}
	defer func() { _ = cm.Close() }()

	sig, err := model.DefaultSignature()
	if err != nil {
		return err
	}
	if len(sig.Inputs()) == 0 || len(sig.Outputs()) == 0 {
		return fmt.Errorf("expected at least 1 input and 1 output tensor, got %d in / %d out", len(sig.Inputs()), len(sig.Outputs()))
	}

	dims := tensor.Shape{2, 3}
	for i := range sig.Inputs() {
		if rErr := cm.ResizeInputNonStrict(sig.Index(), i, dims); rErr != nil {
			return rErr
		}
	}
	outLayouts, err := cm.OutputLayouts(sig.Index(), true)
	if err != nil {
		return err
	}
	inLayout, err := cm.InputLayout(sig.Index(), 0)
	if err != nil {
		return err
	}
	fmt.Printf("Resolved shapes: in=%s out=%s\n", inLayout.Shape, outLayouts[0].Shape)

	inBufs, err := cm.CreateInputBuffers(sig.Index())
	if err != nil {
		return err
	}
	defer closeBufs(inBufs)

	for i, buf := range inBufs {
		wErr := buf.ViewWrite(func(vals []float32) error {
			for k := range vals {
				vals[k] = float32((i+1)*10 + k)
			}
			return nil
		})
		if wErr != nil {
			return wErr
		}
	}

	outBufs, err := cm.CreateOutputBuffers(sig.Index())
	if err != nil {
		return err
	}
	defer closeBufs(outBufs)

	async, err := cm.RunAsync(ctx, sig.Index(), inBufs, outBufs)
	if err != nil {
		return err
	}
	if async {
		for _, ob := range outBufs {
			if wErr := ob.Wait(-1); wErr != nil {
				return wErr
			}
		}
	}

	var outVals []float32
	if err := outBufs[0].ViewRead(func(vals []float32) error {
		outVals = slices.Clone(vals)
		return nil
	}); err != nil {
		return err
	}

	fmt.Printf("RunAsync (async=%v) output=%v\n", async, outVals)
	if dm, dmErr := cm.DelegationMetrics(); dmErr == nil {
		fmt.Printf("DelegatedNodes: total=%d accelerators=%d\n", dm.TotalNodeCount, len(dm.Accelerators))
	}
	return nil
}

// closeBufs closes every TensorBuffer handle in bufs, ignoring individual
// close errors during deferred cleanup.
func closeBufs(bufs []*litert.TensorBuffer) {
	for _, b := range bufs {
		_ = b.Close()
	}
}
