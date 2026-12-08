# quickstart

Opens a `.tflite` model with automatic LiteRT runtime provisioning, prints the runtime ABI version, and executes one-shot inference.

## What this example shows

The program wires the direct `Engine` API end to end on a static `float32` model:

- `litert.Open` with `WithAutoFetch()`, `WithLibDir`, `WithAccelerator(litert.AccelCPU)`, `WithCPUOptions`, and `WithLogSeverity`
- `litert.RuntimeABIVersion` to report the loaded C API ABI version
- `eng.DefaultSignature()` and `inSpec.Type.NumElements()` to size input data from model metadata
- `eng.Run` with `litert.Inputs` and `outputs.FirstSlice[float32]()` to retrieve the first output tensor

## Prerequisites

Install Go `1.27` or newer. Provide a `.tflite` model (defaults to `testdata/simple_l2_norm.tflite`) and optionally point `-lib` or `LITERT_LIB` to a directory containing LiteRT `2.4.1` shared libraries.

## Flags

All flags have defaults so the command runs immediately from the repository root:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to a statically sized `float32` `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

## Run

Run from the repository root using automatic runtime provisioning, or pass `-lib` to reuse a staged runtime directory:

```sh
go run ./examples/quickstart
```

## Example output

Running against `testdata/simple_l2_norm.tflite` on CPU produces output in the following format (runtime log lines vary by host and available delegates):

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
LiteRT ABI: 1.7.0
Output "tfl.l2_normalization" len=768 first=0.036084
```

## Notes

`quickstart` assumes the model's first input tensor has a static shape (`NumElements` succeeds and is non-zero) and `float32` element type. For dynamic-shape models or explicit buffer reuse, see [low-level](../low-level/README.md). For metadata-driven high-level pipelines, see [classify-image](../classify-image/README.md) and [embed-search](../embed-search/README.md).
