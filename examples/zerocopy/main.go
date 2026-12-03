// Command zerocopy binds 64-byte-aligned Go memory directly to a litert.Runner
// via AllocHostBuffer to run inference without copying into managed runtime memory.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "zerocopy: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	opts := []litert.OpenOption{
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if *libDir != "" {
		opts = append(opts, litert.WithLibDir(*libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, *modelPath, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	sig := eng.DefaultSignature()
	inSpec, err := sig.Input(0)
	if err != nil {
		return err
	}
	outSpec, err := sig.Output(0)
	if err != nil {
		return err
	}
	if inSpec.Type.ElementType != litert.ElementFloat32 || outSpec.Type.ElementType != litert.ElementFloat32 {
		return fmt.Errorf("expected float32 I/O tensors, got in=%s out=%s", inSpec.Type.ElementType, outSpec.Type.ElementType)
	}

	inHost, err := litert.AllocHostBuffer[float32](inSpec.Type.Shape...)
	if err != nil {
		return err
	}
	defer func() { _ = inHost.Close() }()

	outHost, err := litert.AllocHostBuffer[float32](outSpec.Type.Shape...)
	if err != nil {
		return err
	}
	defer func() { _ = outHost.Close() }()

	runner, err := litert.NewRunner(
		eng.CompiledModel(),
		sig.Index(),
		[]*litert.TensorBuffer{inHost.Buffer()},
		[]*litert.TensorBuffer{outHost.Buffer()},
	)
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	inFloats := inHost.Data()
	for i := range inFloats {
		inFloats[i] = 1.0
	}

	if err := runner.Run(ctx); err != nil {
		return err
	}
	outFloats := outHost.Data()
	fmt.Printf("Zero-copy output %q len=%d first=%.6f\n", outSpec.Name, len(outFloats), outFloats[0])
	return nil
}
