# embed-search

Loads a `.tflite` model from in-memory bytes with `litert.OpenBytes`, reuses a pre-allocated `Runner` to encode synthetic candidates, and ranks them by cosine similarity.

## What this example shows

The program pairs in-memory model loading with reusable buffer execution and similarity scoring:

- `litert.OpenBytes` to load a `.tflite` model directly from a `[]byte` buffer (compatible with `//go:embed`)
- `eng.NewRunner()` to pre-allocate native input/output buffers across repeated calls
- `litert.WriteSlice` and `litert.ReadSliceInto` for zero-allocation buffer transfers
- `tensor.L2Normalize` and `tensor.CosineSimilarity` to compare `baseline`, `similar`, and `orthogonal` candidate vectors

## Prerequisites

Install Go `1.26.2` or newer. By default, the program runs against `testdata/simple_l2_norm.tflite`.

## Flags

All flags have defaults so the command runs immediately from the repository root:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to a statically sized `float32` embedding `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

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

Both the first input tensor and first output tensor must report static element counts (`NumElements()`) and accept `float32` values.
