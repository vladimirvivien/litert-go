# Generate Embeddings & Similarity Search

Load `.tflite` models into memory via `litert.OpenBytes`, compute dense feature vectors across repeated `Runner` calls, L2-normalize outputs, and rank matches with cosine similarity. The complete runnable program lives in [`examples/embed-search/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go) (paired with the minimal pair-comparison example in [`examples/embed/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)).

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~8 min</span>
  <span class="lrt-pill lrt-pill--emerald">Vector Embeddings</span>
  <span class="lrt-pill lrt-pill--amber">L2Normalize + CosineSimilarity</span>
  <span class="lrt-pill lrt-pill--violet">OpenBytes + Runner</span>
</div>

---

## Step 1 — Load Model Bytes with `litert.OpenBytes`

Read a `.tflite` model file into memory (or bundle it inside a standalone binary using Go's `//go:embed`) and pass the byte slice to `litert.OpenBytes`. While the `Engine` stays open, treat `modelBytes` as read-only because LiteRT pins the slice in place without copying weights.

```go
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
```

!!! tip "Embedding weights in a single binary"

    In an application outside the repository, replace `os.ReadFile(*modelPath)` with `//go:embed model.tflite` and pass that `[]byte` directly to `litert.OpenBytes(ctx, modelBytes, ...)`.

---

## Step 2 — Reuse a Pre-Allocated `Runner` Across Inputs

Allocate input and output `TensorBuffer` handles once with `eng.NewRunner()`, then compute unit-normalized embeddings for every item:

```go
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
```

---

## Step 3 — Rank Matches with `tensor.CosineSimilarity`

Compare normalized embeddings with `tensor.CosineSimilarity` to build local image similarity, audio fingerprinting, or feature-vector search in pure Go:

```go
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
```

---

## Run the Repository Examples

Run [`examples/embed-search`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go) directly against the included `testdata/simple_l2_norm.tflite` fixture:

```bash
go run ./examples/embed-search
```

```text
CosineSimilarity(baseline, similar   ) = 0.998758
CosineSimilarity(baseline, orthogonal) = 0.004908
```

Or run the minimal two-vector comparison in [`examples/embed`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go):

```bash
go run ./examples/embed -model testdata/simple_l2_norm.tflite
```

```text
Embedding dim=768, CosineSimilarity(A, B) = 0.659991
```

## Next Steps

* Review every `Engine`, `Runner`, and zero-copy buffer method in [Engine & Runner](engine-and-runner.md).
* Measure warm-up and steady-state latency in [Accelerators & Performance](accelerators-and-performance.md).
