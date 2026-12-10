# low-level

Drives `litert.Environment`, `Model`, `Options`, `CompiledModel`, dynamic shape resizing, scoped `ViewRead`/`ViewWrite` buffer views, and `RunAsync` directly without the `Engine` wrapper.

## What this example shows

The program walks through the complete low-level runtime lifecycle on a dynamic-shape model:

- Manual runtime discovery and initialization via `loader.EnvVar`, `libfetch.Fetch`, and `litert.Init`
- Explicit handle creation and LIFO teardown (`Environment` -> `Model` -> `Options` -> `CompiledModel` -> `TensorBuffer`)
- Dynamic input shape resizing with `cm.ResizeInputNonStrict` to `{2, 3}` and shape inspection via `cm.OutputLayouts` and `cm.InputLayout`
- Batch buffer creation (`cm.CreateInputBuffers`, `cm.CreateOutputBuffers`)
- Scoped zero-copy mapped access (`buf.ViewWrite` and `buf.ViewRead`)
- Asynchronous execution (`cm.RunAsync`) with `ob.Wait(-1)` and delegation inspection (`cm.DelegationMetrics`)

## Prerequisites

Install Go `1.27` or newer. Uses `testdata/simple_add_dynamic_shape.tflite` by default.

## Flags

All flags have defaults so the command runs immediately from the repository root:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_add_dynamic_shape.tflite` | Path to a `float32` `.tflite` model supporting `{2, 3}` inputs. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Run from the repository root:

```sh
go run ./examples/low-level
```

## Example output

Running against `testdata/simple_add_dynamic_shape.tflite` resizes both inputs to `[2 3]`, sums `[10..15]` and `[20..25]`, and prints the result alongside delegation counts:

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Resolved shapes: in=[2, 3] out=[2, 3]
RunAsync (async=false) output=[30 32 34 36 38 40]
DelegatedNodes: total=1 accelerators=1
```

## Notes

`ResizeInputNonStrict` runs before `CreateInputBuffers` and `CreateOutputBuffers` so the runtime allocates buffers sized to `[2 3]`. Because CPU XNNPACK executes synchronously, `RunAsync` returns `async=false`; GPU or NPU delegates may return `async=true` and require `Wait(-1)` on output buffers before `ViewRead`.
