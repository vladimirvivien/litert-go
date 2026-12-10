// Command embed-search loads a .tflite model from memory via OpenBytes,
// binds a reusable Runner to pkg/pipeline for normalized embeddings, and ranks
// candidates by cosine similarity.
package main

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// main executes the embed-search CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "embed-search: %v\n", err)
		os.Exit(1)
	}
}

// run loads a .tflite model from memory with litert.OpenBytes, binds a
// reusable Runner to a L2-normalized embedding pipeline, encodes three sample
// vectors, and prints cosine similarity against the baseline.
func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 embedding .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	modelBytes, err := os.ReadFile(*modelPath)
	if err != nil {
		return err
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

	eng, err := litert.OpenBytes(ctx, modelBytes,
		litert.WithLibDir(dir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	embed, err := pipeline.New(runner,
		pipeline.Vector[float32](),
		pipeline.Embedding(pipeline.L2Normalize()),
	)
	if err != nil {
		return err
	}

	sig := eng.DefaultSignature()
	if sig == nil || len(sig.Inputs()) == 0 {
		return fmt.Errorf("model signature has no input tensors")
	}
	inCount, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || inCount == 0 {
		return fmt.Errorf("expected statically sized input tensor, got %v", sig.Inputs()[0].Type.Shape)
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
		emb, encErr := embed.Run(ctx, it.Vec)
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

// makePattern builds a deterministic n-element float32 test vector alternating
// between a sine-modulated value around a on even indices and b on odd indices.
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
