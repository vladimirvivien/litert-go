# inspect

Prints LiteRT runtime ABI version, model signatures, tensor shapes, element types, quantization parameters, parsed `TFLITE_METADATA`, and trailing ZIP associated files.

## What this example shows

The program exposes model and runtime introspection APIs on `Engine` and `pkg/litert`:

- `litert.RuntimeABIVersion()` to verify the loaded native library ABI
- `eng.Accelerators()` (wrapping `Environment.Accelerators()`) to list registered accelerators and their supported hardware bitmasks
- `eng.Signatures()` (falling back to `eng.DefaultSignature()`) and `TensorSpec` inspection
- Quantization reporting for `QuantPerTensor`, `QuantPerChannel`, and `QuantBlockWise`
- `eng.ParsedMetadata()` for `"TFLITE_METADATA"` FlatBuffer fields (name, version, author, license, `ContentProperties` image/bbox/audio metadata, normalization `mean`/`std`, `ScoreThresholding`, associated files)
- `litert.ReadAssociatedFiles(modelPath)` for appended `.tflite` ZIP entries and `eng.Metadata(key)` for arbitrary raw metadata blobs

## Prerequisites

Install Go `1.27` or newer and supply a `.tflite` model path via `-model`.

## Flags

Specify `-model` and optionally point `-lib` to a staged runtime directory or `-meta` to print a specific raw metadata key:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to the `.tflite` model file to inspect. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |
| `-meta` | `""` | Optional metadata key to read raw bytes from via `Engine.Metadata`. |

## Run

Inspect one of the included test fixtures from the repository root:

```sh
go run ./examples/inspect -model testdata/simple_l2_norm.tflite
```

## Example output

Running against `testdata/simple_l2_norm.tflite` prints its runtime ABI and signature tensors:

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
LiteRT ABI: 1.7.0
Accelerators: GPU WebGPU (GPU, v1.0.0), CpuAccelerator (CPU, v1.0.0)
Model: testdata/simple_l2_norm.tflite

Signature [0] <placeholder signature>(arg0: f32[1, 768]) -> (tfl.l2_normalization: f32[1, 768]):
  input[0] "arg0" dtype=f32 shape=[1, 768]
  output[0] "tfl.l2_normalization" dtype=f32 shape=[1, 768]
```

## Notes

`TFLITE_METADATA` and `Associated Files` sections print only when the `.tflite` model embeds a `"TFLITE_METADATA"` FlatBuffer or an appended ZIP archive (common in public MediaPipe and Coral/TFHub vision/audio models). On Windows, LiteRT `2.5.0`'s `libLiteRt.dll` omits `LiteRtGetAcceleratorName` and `LiteRtGetAcceleratorVersion`, so entries print as `accelerator[0] (GPU), accelerator[1] (CPU)`.
