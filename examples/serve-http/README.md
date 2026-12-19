# serve-http

Runs a concurrent standard-library `net/http` inference server backed by `litert.Engine` and `litert.RunnerPool` with request-scoped timeouts, payload limits, startup slot warmup, health reporting, and graceful shutdown.

## What this example shows

- `litert.Engine.NewRunnerPool` sized with `poolSize * NumThreads <= runtime.GOMAXPROCS(0)` (auto-computed when `-pool` or `-threads` is `0`)
- Startup warmup across every pool slot so steady-state requests avoid first-run compilation and allocation overhead
- Request bounding with `http.MaxBytesReader` (1 MiB cap) and strict JSON decoding (`DisallowUnknownFields`)
- Per-request `context.WithTimeout` covering both pool wait and native cancellation (`context.DeadlineExceeded` → `504`, `context.Canceled`/`litert.ErrCancelled` → `408`, `litert.ErrClosed` → `503`)
- `GET /healthz` reporting runtime ABI, registered accelerators, pool capacity, and live handle counts (`-tags litertprofile`)
- Graceful shutdown draining HTTP requests before closing the pool and engine in LIFO order

## Prerequisites

Install Go `1.27` or newer. Provide a local `.tflite` model (defaults to `testdata/simple_l2_norm.tflite`) and optionally point `-lib` or `LITERT_LIB` to a pre-staged LiteRT library directory.

## Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-addr` | `:8080` | HTTP listen address. |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to a statically sized `float32` `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |
| `-pool` | `0` | Number of concurrent `RunnerPool` slots (`0` = `max(1, GOMAXPROCS/2)`). |
| `-threads` | `0` | XNNPACK threads per slot (`0` = `max(1, GOMAXPROCS/pool)`). |
| `-timeout` | `5s` | Per-request timeout covering pool wait and native inference. |
| `-gpu` | `false` | Prefer `AccelGPU \| AccelCPU` instead of CPU-only execution. |
| `-cache-dir` | `""` | Optional persistent directory for LiteRT and GPU program caches. |

## Run

```sh
go run ./examples/serve-http -addr :8080
```

Pre-staged runtime with persistent cache:

```sh
go run ./examples/libfetch -dir .cache/litert-latest -version latest
LITERT_LIB="$PWD/.cache/litert-latest" go run ./examples/serve-http -addr :8080 -cache-dir .cache/model-cache
```

## Sample Requests

Check service health and accelerator visibility:

```sh
curl -s http://localhost:8080/healthz
```

```json
{
  "status": "ok",
  "abi": "1.7.0",
  "accelerators": ["CpuAccelerator (CPU, v1.0.0)"],
  "pool_size": 4,
  "pool_available": 4,
  "input_name": "arg0",
  "input_len": 768,
  "output_len": 768,
  "live_handles": -1
}
```

*(When built with `-tags litertprofile`, `live_handles` reports the exact count from `litert.HandleProfile().Count()` instead of `-1`.)*

Run inference against the default 768-element L2-normalization model:

```sh
PAYLOAD=$(python3 -c 'import json; print(json.dumps({"values": [2.0]*768}))')
curl -s -X POST http://localhost:8080/infer -H 'Content-Type: application/json' -d "$PAYLOAD"
```

## Testing

Offline validation tests run with the standard test suite:

```sh
go test -race -v ./examples/serve-http/...
```

Live concurrent load and leak-free shutdown verification:

```sh
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -tags litertprofile -race -v -count=1 ./examples/serve-http/...
```

## See Also

- [Production Cookbook](../../docs/production-cookbook.md) — pool sizing, container packaging, cache warming, observability, and benchmark methodology.
