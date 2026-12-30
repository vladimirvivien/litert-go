# custom-op

Registers a Go-backed `litert.CustomOpKernel` (`"MyCustomOp"` v1) without CGO and executes `testdata/simple_model_custom_op.tflite` through both `Engine.Run` and a concurrent `RunnerPool`.

## What this example shows

- Implementing `litert.CustomOpKernel` (`Init`, `OutputLayouts`, `Run`, `Close`) in pure Go
- Registering a custom kernel via `litert.WithCustomOpKernel("MyCustomOp", 1, kernel)` (low-level callers use `opts.AddCustomOpKernel(...)`)
- Reading and writing borrowed `*litert.TensorBuffer` views safely inside `Run` (`ReadSlice[float32]()`, `ViewWrite`) without retaining them after return
- Sharing a goroutine-safe kernel across concurrent `Engine.NewRunnerPool` slots while tracking `Init`, `OutputLayouts`, `Run`, and `Close` callbacks

## Prerequisites

Install Go `1.27` or newer. Uses the committed `testdata/simple_model_custom_op.tflite` fixture by default.

## Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_model_custom_op.tflite` | Path to the custom-op `.tflite` model file. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |
| `-pool` | `2` | Concurrent `RunnerPool` size. |

## Run

```sh
go run ./examples/custom-op
```

## Example output

```text
Model: testdata/simple_model_custom_op.tflite (op=MyCustomOp v1, pool=2)
Inputs: arg0=[1 2] arg1=[10 20]
Engine.Run output: [11 22]
RunnerPool (4 concurrent runs): verified
Callbacks: Init=3 OutputLayouts=3 Run=5 Close=3
```

## Notes

- LiteRT passes borrowed `TensorBuffer` handles into `Run`; `litert-go` invalidates the Go wrappers immediately when `Run` returns, so copy any required data into Go-owned slices inside `Run`.
- Because `Engine.NewRunnerPool` compiles independent interpreter slots sharing the same `CustomOpKernel` value, keep kernel state goroutine-safe (for example using `sync/atomic` or a mutex).
