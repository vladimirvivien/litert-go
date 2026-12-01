// Command zerocopy binds 64-byte-aligned Go slices directly to a litert.Runner
// via NewHostBuffer to run inference without copying into managed runtime memory.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"unsafe"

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
	inSpec := sig.Inputs()[0]
	outSpec := sig.Outputs()[0]
	if inSpec.Type.ElementType != litert.ElementFloat32 || outSpec.Type.ElementType != litert.ElementFloat32 {
		return fmt.Errorf("expected float32 I/O tensors, got in=%s out=%s", inSpec.Type.ElementType, outSpec.Type.ElementType)
	}

	inElems, okIn := inSpec.Type.NumElements()
	inByteLen, okInBytes := inSpec.Type.ByteSize()
	outElems, okOut := outSpec.Type.NumElements()
	outByteLen, okOutBytes := outSpec.Type.ByteSize()
	if !okIn || !okInBytes || !okOut || !okOutBytes || inElems == 0 || outElems == 0 {
		return fmt.Errorf("expected statically sized tensors")
	}

	inBytes := litert.AllocAlignedBytes(int(inByteLen))
	outBytes := litert.AllocAlignedBytes(int(outByteLen))

	inBuf, err := litert.NewHostBuffer(inSpec.Type, inBytes)
	if err != nil {
		return err
	}
	defer func() { _ = inBuf.Close() }()

	outBuf, err := litert.NewHostBuffer(outSpec.Type, outBytes)
	if err != nil {
		return err
	}
	defer func() { _ = outBuf.Close() }()

	runner, err := litert.NewRunner(
		eng.CompiledModel(),
		sig.Index(),
		[]*litert.TensorBuffer{inBuf},
		[]*litert.TensorBuffer{outBuf},
	)
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	inFloats := unsafe.Slice((*float32)(unsafe.Pointer(&inBytes[0])), inElems)
	outFloats := unsafe.Slice((*float32)(unsafe.Pointer(&outBytes[0])), outElems)
	for i := range inFloats {
		inFloats[i] = 1.0
	}

	if err := runner.Run(ctx); err != nil {
		return err
	}
	fmt.Printf("Zero-copy output %q len=%d first=%.6f\n", outSpec.Name, len(outFloats), outFloats[0])
	return nil
}
