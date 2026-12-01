# Generate Embeddings & Similarity Search

Embed `.tflite` models directly inside your Go binary using `//go:embed`, compute dense feature vectors across repeated `Runner` calls, L2-normalize outputs, and rank matches with cosine similarity.

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~8 min</span>
  <span class="lrt-pill lrt-pill--emerald">Vector Embeddings</span>
  <span class="lrt-pill lrt-pill--amber">L2Normalize + CosineSimilarity</span>
  <span class="lrt-pill lrt-pill--violet">OpenBytes + Runner</span>
</div>

---

## Step 1 — Load a Model from Disk or `//go:embed`

Ship single-binary AI tools by bundling a `.tflite` model with Go's `embed` package and loading it via `litert.OpenBytes`. While the `Engine` stays open, treat the backing `[]byte` slice as read-only because LiteRT pins it in place without copying the flatbuffer weights.

```go
package main

import (
	"context"
	_ "embed"
	"fmt"
	"log"
	"math"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

//go:embed testdata/simple_l2_norm.tflite
var modelBytes []byte

func main() {
	ctx := context.Background()
	eng, err := litert.OpenBytes(ctx, modelBytes,
		litert.WithAutoFetch(),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		log.Fatalf("OpenBytes: %v", err)
	}
	defer func() { _ = eng.Close() }()
```

*(When running outside the repository root, replace `testdata/simple_l2_norm.tflite` with the path to your embedded `.tflite` model file or call `litert.Open` with a filesystem path.)*

---

## Step 2 — Reuse a Pre-Allocated `Runner` Across Inputs

Allocate input and output `TensorBuffer` handles once with `eng.NewRunner()`, then compute unit-normalized embeddings for a slice of inputs:

```go
	runner, err := eng.NewRunner()
	if err != nil {
		log.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	sig := eng.DefaultSignature()
	inCount, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || inCount == 0 {
		log.Fatal("expected statically sized input tensor")
	}
	outCount, _ := sig.Outputs()[0].Type.NumElements()

	rawOut := make([]float32, outCount)
	encode := func(vec []float32) ([]float32, error) {
		if err := litert.WriteSlice(runner.Input(0), vec); err != nil {
			return nil, err
		}
		if err := runner.Run(ctx); err != nil {
			return nil, err
		}
		if err := litert.ReadSliceInto(runner.Output(0), rawOut); err != nil {
			return nil, err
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
	var index []indexed
	for _, it := range items {
		emb, err := encode(it.Vec)
		if err != nil {
			log.Fatalf("encode %s: %v", it.Name, err)
		}
		index = append(index, indexed{Name: it.Name, Emb: emb})
	}

	query := index[0].Emb
	for _, entry := range index[1:] {
		sim, err := tensor.CosineSimilarity(query, entry.Emb)
		if err != nil {
			log.Fatalf("similarity: %v", err)
		}
		fmt.Printf("CosineSimilarity(baseline, %-10s) = %.6f\n", entry.Name, sim)
	}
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

## Run the Repository Example

Run [`examples/embed`](https://github.com/vladimirvivien/litert-go/tree/main/examples/embed) immediately with the included `testdata/simple_l2_norm.tflite` model fixture:

```bash
go run ./examples/embed -model testdata/simple_l2_norm.tflite
```

```text
Embedding dim=768, CosineSimilarity(A, B) = 0.725275
```

## Next Steps

* Review every `Engine`, `Runner`, and zero-copy buffer method in [Engine & Runner](engine-and-runner.md).
* Measure warm-up and steady-state latency in [Accelerators & Performance](accelerators-and-performance.md).
