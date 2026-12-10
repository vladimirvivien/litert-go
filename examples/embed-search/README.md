# embed-search

Loads a `.tflite` model from in-memory bytes with `litert.OpenBytes`, binds a pre-allocated `Runner` to `pkg/pipeline` (`pipeline.Vector` + `pipeline.Embedding`), and ranks candidates by cosine similarity.

## What this example shows

The program pairs in-memory model loading with reusable `Runner` buffers and `pkg/pipeline` vector inference:

- `litert.OpenBytes` to load a `.tflite` model directly from a `[]byte` buffer (compatible with `//go:embed`)
- `eng.NewRunner()` to pre-allocate native input/output buffers across repeated calls
- `pipeline.New(runner, pipeline.Vector[float32](), pipeline.Embedding(pipeline.L2Normalize()))` for typed input validation, zero-copy buffer reads, and unit L2 normalization
- `tensor.CosineSimilarity` to compare `baseline`, `similar`, and `orthogonal` candidate vectors

## Prerequisites

Install Go `1.27` or newer. By default, the program runs against `testdata/simple_l2_norm.tflite`.

## Flags

All flags have defaults so the command runs immediately from the repository root:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to a statically sized `float32` embedding `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Run the in-memory embedding search demo from the repository root:

```sh
go run ./examples/embed-search
```

## Example output

Running against `testdata/simple_l2_norm.tflite` prints similarity scores comparing `baseline` against `similar` and `orthogonal` vectors:

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
CosineSimilarity(baseline, similar   ) = 0.998758
CosineSimilarity(baseline, orthogonal) = 0.004908
```

## Notes

Both the first input tensor and first output tensor must accept `float32` values (`pipeline.Vector[float32]()` validates the dtype at construction time). For an explicit lower-level one-shot embedding comparison without `pkg/pipeline`, see [embed](../embed/README.md).
