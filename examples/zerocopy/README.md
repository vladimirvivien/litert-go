# zerocopy

Allocates 64-byte-aligned Go host memory with `litert.AllocHostBuffer` and binds it directly to a `litert.Runner` so inference reads and writes Go backing slices without copying through managed runtime buffers.

## What this example shows

The program demonstrates direct host-memory buffer binding without `unsafe`:

- `sig.Input(0)` and `sig.Output(0)` to validate tensor shapes and `float32` dtypes
- `litert.AllocHostBuffer[float32](shape...)` to allocate 64-byte-aligned Go slices pinned for the native runtime
- `HostBuffer.Buffer()` passed to `litert.NewRunner(cm, sigIdx, inBufs, outBufs)`
- Direct slice writes and reads via `HostBuffer.Data()` around `runner.Run(ctx)`

## Prerequisites

Install Go `1.27` or newer. Uses `testdata/simple_l2_norm.tflite` by default.

## Flags

All flags have defaults so the command runs immediately from the repository root:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to a `float32` `.tflite` model with `float32` I/O tensors. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Run from the repository root:

```sh
go run ./examples/zerocopy
```

## Example output

Running against `testdata/simple_l2_norm.tflite` writes `1.0` directly into the input host buffer and reads the normalized output back in place:

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Zero-copy output "tfl.l2_normalization" len=768 first=0.036084
```

## Notes

`zerocopy` rejects models whose first input or output tensor is not `float32`. Each `*HostBuffer[T]` owns pinned memory and must be closed (`inHost.Close()`, `outHost.Close()`) after the `Runner` finishes.
