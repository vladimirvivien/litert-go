// Command quickstart opens a .tflite model using automatic LiteRT runtime
// provisioning, prints the ABI version, and executes one-shot inference.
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
		fmt.Fprintf(os.Stderr, "quickstart: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	opts := []litert.OpenOption{
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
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

	if abi, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		fmt.Println("LiteRT ABI:", abi)
	}

	sig := eng.DefaultSignature()
	if sig == nil || len(sig.Inputs()) == 0 || len(sig.Outputs()) == 0 {
		return fmt.Errorf("model signature missing inputs or outputs")
	}
	inSpec := sig.Inputs()[0]
	outSpec := sig.Outputs()[0]

	n, ok := inSpec.Type.NumElements()
	if !ok || n == 0 {
		return fmt.Errorf("expected statically sized input tensor, got %v", inSpec.Type.Shape)
	}
	inData := make([]float32, n)
	for i := range inData {
		inData[i] = 2.0
	}

	outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: inData})
	if err != nil {
		return err
	}

	res, err := outputs.FirstSlice[float32]()
	if err != nil {
		return err
	}
	if len(res) == 0 {
		fmt.Printf("Output %q len=0\n", outSpec.Name)
		return nil
	}
	fmt.Printf("Output %q len=%d first=%.6f\n", outSpec.Name, len(res), res[0])
	return nil
}
