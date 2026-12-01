// Command embed-search loads a .tflite model from memory via OpenBytes,
// reuses a pre-allocated Runner to compute normalized embeddings, and ranks
// candidates by cosine similarity.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "embed-search: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 embedding .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	modelBytes, err := os.ReadFile(*modelPath)
	if err != nil {
		return err
	}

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
	eng, err := litert.OpenBytes(ctx, modelBytes, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	sig := eng.DefaultSignature()
	inCount, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || inCount == 0 {
		return fmt.Errorf("expected statically sized input tensor, got %v", sig.Inputs()[0].Type.Shape)
	}
	outCount, ok := sig.Outputs()[0].Type.NumElements()
	if !ok || outCount == 0 {
		return fmt.Errorf("expected statically sized output tensor, got %v", sig.Outputs()[0].Type.Shape)
	}

	rawOut := make([]float32, outCount)
	encode := func(vec []float32) ([]float32, error) {
		if wErr := litert.WriteSlice(runner.Input(0), vec); wErr != nil {
			return nil, wErr
		}
		if rErr := runner.Run(ctx); rErr != nil {
			return nil, rErr
		}
		if rdErr := litert.ReadSliceInto(runner.Output(0), rawOut); rdErr != nil {
			return nil, rdErr
		}
		return tensor.L2Normalize(rawOut), nil
	}

	items := []struct {
		Name string
		Vec  []float32
	}{
		{Name: "baseline", Vec: makePattern(inCount, 1.0, 0.0)},
		{Name: "similar", Vec: makePattern(inCount, 1.0, 0.05)},
		{Name: "orthogonal", Vec: makePattern(inCount, 0.0, 1.0)},
	}

	type indexed struct {
		Name string
		Emb  []float32
	}
	index := make([]indexed, 0, len(items))
	for _, it := range items {
		emb, encErr := encode(it.Vec)
		if encErr != nil {
			return fmt.Errorf("encode %s: %w", it.Name, encErr)
		}
		index = append(index, indexed{Name: it.Name, Emb: emb})
	}

	query := index[0].Emb
	for _, entry := range index[1:] {
		sim, simErr := tensor.CosineSimilarity(query, entry.Emb)
		if simErr != nil {
			return simErr
		}
		fmt.Printf("CosineSimilarity(baseline, %-10s) = %.6f\n", entry.Name, sim)
	}
	return nil
}

func makePattern(n int, a, b float32) []float32 {
	v := make([]float32, n)
	for i := range n {
		if i%2 == 0 {
			v[i] = a + float32(math.Sin(float64(i)))*0.1
		} else {
			v[i] = b
		}
	}
	return v
}
