// Command low-level drives Environment, Model, Options, CompiledModel,
// TensorBuffer, dynamic shape resizing, and RunAsync directly.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"slices"
	"unsafe"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "low-level: %v\n", err)
		os.Exit(1)
	}
}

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
		dir, fetchErr = libfetch.Fetch(ctx)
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

	dims := []int32{2, 3}
	for i := range sig.Inputs() {
		if rErr := cm.ResizeInputNonStrict(sig.Index(), i, dims); rErr != nil {
			return rErr
		}
	}
	outLayouts, err := cm.OutputLayouts(sig.Index(), len(sig.Outputs()), true)
	if err != nil {
		return err
	}
	inLayout, err := cm.InputLayout(sig.Index(), 0)
	if err != nil {
		return err
	}
	fmt.Printf("Resolved shapes: in=%v out=%v\n", inLayout.Dimensions, outLayouts[0].Dimensions)

	const numElems = 6
	inSpecs := sig.Inputs()
	inBufs := make([]*litert.TensorBuffer, len(inSpecs))
	for i, sp := range inSpecs {
		reqs, reqErr := cm.InputBufferRequirements(sig.Index(), i)
		if reqErr != nil {
			return reqErr
		}
		tt := litert.TensorType{ElementType: sp.Type.ElementType, Shape: dims}
		buf, bErr := litert.NewBufferFromRequirements(env, tt, reqs)
		if bErr != nil {
			return bErr
		}
		defer func() { _ = buf.Close() }()

		addr, lockErr := buf.Lock(litert.LockWrite)
		if lockErr != nil {
			return lockErr
		}
		vals := unsafe.Slice((*float32)(addr), numElems)
		for k := range numElems {
			vals[k] = float32((i+1)*10 + k)
		}
		if uErr := buf.Unlock(); uErr != nil {
			return uErr
		}
		inBufs[i] = buf
	}

	outSpec := sig.Outputs()[0]
	outReqs, err := cm.OutputBufferRequirements(sig.Index(), 0)
	if err != nil {
		return err
	}
	outTT := litert.TensorType{ElementType: outSpec.Type.ElementType, Shape: outLayouts[0].Dimensions}
	outBuf, err := litert.NewBufferFromRequirements(env, outTT, outReqs)
	if err != nil {
		return err
	}
	defer func() { _ = outBuf.Close() }()

	async, err := cm.RunAsync(ctx, sig.Index(), inBufs, []*litert.TensorBuffer{outBuf})
	if err != nil {
		return err
	}
	if async {
		if wErr := outBuf.Wait(-1); wErr != nil {
			return wErr
		}
	}

	outAddr, err := outBuf.Lock(litert.LockRead)
	if err != nil {
		return err
	}
	outVals := slices.Clone(unsafe.Slice((*float32)(outAddr), numElems))
	if err := outBuf.Unlock(); err != nil {
		return err
	}

	fmt.Printf("RunAsync (async=%v) output=%v\n", async, outVals)
	if dm, dmErr := cm.DelegationMetrics(); dmErr == nil {
		fmt.Printf("DelegatedNodes: total=%d accelerators=%d\n", dm.TotalNodeCount, len(dm.Accelerators))
	}
	return nil
}
