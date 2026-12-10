# embed

Runs a float32 embedding or normalization `.tflite` model twice via `Engine.Run`, L2-normalizes both outputs, and prints their cosine similarity.

## What this example shows

The program demonstrates one-shot embedding extraction and vector math across `pkg/litert` and `pkg/tensor`:

- `libfetch.Fetch(ctx, libfetch.LatestVersion)` paired with `litert.Open(..., litert.WithLibDir(dir))`
- `eng.DefaultSignature()` and `inSpec.Type.NumElements()` for static input sizing
- `eng.Run` called on two deterministic float32 input vectors (`A` and `B`)
- `outputs.FirstSlice[float32]()` to retrieve each embedding slice
- `tensor.L2Normalize` and `tensor.CosineSimilarity`

## Prerequisites

Install Go `1.27` or newer. Supply a static `float32` model (for example `testdata/simple_l2_norm.tflite`).

## Flags

Pass `-model` to select the `.tflite` graph and optionally `-lib` to specify a staged LiteRT directory:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a static `float32` embedding `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Run against the included `testdata/simple_l2_norm.tflite` fixture:

```sh
go run ./examples/embed -model testdata/simple_l2_norm.tflite
```

## Example output

Running against `testdata/simple_l2_norm.tflite` prints the vector dimension and similarity score:

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Embedding dim=768, CosineSimilarity(A, B) = 0.659991
```

## Notes

`embed` generates two synthetic `float32` input vectors sized to `inSpec.Type.NumElements()` and uses one-shot `Engine.Run` calls. For repeated embedding over many items using a single pre-allocated `Runner` bound to `pkg/pipeline`, see [embed-search](../embed-search/README.md).
