# Generate Embeddings & Similarity Search

Load `.tflite` models into memory via `litert.OpenBytes`, bind a `pkg/pipeline` embedding pipeline onto a reusable `Runner` for L2-normalized vectors, and rank matches with cosine similarity. The vector-search example lives in [`examples/embed-search/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go) (paired with [`examples/embed/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)), and [`examples/embed-images/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-images/main.go) applies the same pipeline to real PNG/JPEG photos using MediaPipe MobileNetV3-Small.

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

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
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
```

!!! tip "Embedding weights in a single binary"

    In an application outside the repository, replace `os.ReadFile(*modelPath)` with `//go:embed model.tflite` and pass that `[]byte` directly to `litert.OpenBytes(ctx, modelBytes, ...)`.

---

## Step 2 — Bind `Runner` to `pkg/pipeline`

Allocate input and output `TensorBuffer` handles once with `eng.NewRunner()`, bind `pipeline.Vector[float32]()` and `pipeline.Embedding(pipeline.L2Normalize())`, and compute unit-normalized embeddings for every item:

```go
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
	inCount, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || inCount == 0 {
		return fmt.Errorf("expected statically sized input tensor, got %v", sig.Inputs()[0].Type.Shape)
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

Or compare real PNG/JPEG photos using MediaPipe MobileNetV3-Small with [`examples/embed-images`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-images/main.go):

```bash
go run ./examples/embed-images -query path/to/query.jpg path/to/photo1.jpg path/to/photo2.jpg
```

## Next Steps

* Review every `Engine`, `Runner`, and zero-copy buffer method in [Engine & Runner](engine-and-runner.md).
* Measure warm-up and steady-state latency in [Accelerators & Performance](accelerators-and-performance.md).
