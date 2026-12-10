# benchmark

Measures warm-up and steady-state inference latency (`min`, `p50`, `mean`, `p95`, `max`) using a pre-allocated `litert.Runner` and prints accelerator delegation metrics.

## What this example shows

The program isolates inference execution time from buffer transfer overhead:

- `libfetch.Fetch(ctx, libfetch.LatestVersion)` (when `-lib` and `LITERT_LIB` are unset) paired with `litert.Open(..., litert.WithLibDir(dir))`, `AccelCPU` (and optional `AccelGPU`), and `CPUOptions`
- `eng.NewRunner()` and one-time input zero-initialization (`TensorBuffer.Clear` with `WriteBytes` fallback)
- Unmeasured `-warmup` iterations followed by `-iters` timed `runner.Run(ctx)` calls
- Summary latency percentiles (`min`, `p50`, `mean`, `p95`, `max`) and throughput (`inf/sec`)
- Accelerator inspection via `eng.CompiledModel().FullyAccelerated()` and `DelegationMetrics()`

## Prerequisites

Install Go `1.27` or newer and supply any `.tflite` model via `-model` (for example `testdata/simple_l2_norm.tflite`).

## Flags

Specify `-model` and adjust iteration count, CPU threads, or GPU delegation as needed:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a `.tflite` model file. |
| `-warmup` | `5` | Number of unmeasured warm-up runs. |
| `-iters` | `50` | Number of timed inference iterations (`> 0`). |
| `-threads` | `4` | CPU XNNPACK thread count. |
| `-gpu` | `false` | Enable `litert.AccelGPU` alongside `litert.AccelCPU` fallback. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Benchmark `testdata/simple_l2_norm.tflite` on CPU:

```sh
go run ./examples/benchmark -model testdata/simple_l2_norm.tflite -warmup 5 -iters 50
```

## Example output

Running against `testdata/simple_l2_norm.tflite` on CPU produces latency percentiles, throughput, and delegation counts (host-specific timing values differ):

```text
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Iterations: 50 (warmup 5)
Latency:    min=0s p50=0s mean=12.652µs p95=0s max=632.6µs
Throughput: 79038.9 inf/sec
FullyAccelerated: false
DelegatedNodes: total=1 accelerators=1
```

## Notes

`benchmark` measures `runner.Run(ctx)` directly with pre-cleared input buffers rather than host-to-device preprocessing or copy overhead. On micro-models whose execution time approaches OS clock granularity, raise `-iters` (for example `-iters 1000`) to capture stable percentiles.
