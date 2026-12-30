# Production Cookbook

This guide covers deploying, sizing, packaging, warming, observing, and benchmarking `litert-go` services in production. For domain-specific model logic, see the step-by-step tutorials for [Image Classification](tutorial-image-classification.md), [Object Detection & Video](tutorial-object-detection.md), [Audio DSP & Log-Mel](tutorial-audio-dsp.md), and [Vector Embeddings](tutorial-embeddings.md).

---

## Production Readiness Checklist

| Concern | `litert-go` Mechanism | Reference |
| :--- | :--- | :--- |
| Concurrent requests | `eng.NewRunnerPool(size)` sharing one `Model` and `Environment` | [Concurrent Serving Architecture](#1-concurrent-serving-architecture-runnerpool-nethttp) |
| CPU thread contention | Size `poolSize * NumThreads <= runtime.GOMAXPROCS(0)` | [Thread & Pool Sizing](#thread-pool-sizing-guide) |
| Backpressure & deadlines | `http.MaxBytesReader` + `context.WithTimeout` into `pool.Do` / `Runner.Run` | [Backpressure, Deadlines & Status Mapping](#backpressure-deadlines-status-mapping) |
| Clean teardown | `signal.NotifyContext` → `http.Server.Shutdown` → `pool.Close()` → `eng.Close()` | [Graceful Shutdown & LIFO Drain](#graceful-shutdown-lifo-drain) |
| Air-gapped / container deploys | Multi-stage `Dockerfile` pre-staging `examples/libfetch` and `examples/modelfetch -sha256` | [Offline & Container Packaging](#2-offline-container-deployment-packaging) |
| Cold-start latency | Persistent `WithCacheDir`, GPU/CPU/CoreAI cache options, and full-pool warmup | [Cold-Start & Cache Warming](#3-cold-start-optimization-compilation-cache-warming) |
| Native memory leaks & fallback | `-tags litertprofile`, startup `Accelerators()` + `DelegationMetrics()`, `cm.Errors()` | [Observability & Leak Gates](#4-observability-leak-gates-startup-capability-checks) |
| Reproducible performance | `examples/benchmark`, `go test -bench -benchmem`, `benchstat` | [Benchmarking Methodology](#5-reproducible-latency-throughput-benchmarking) |

---

## 1. Concurrent Serving Architecture (`RunnerPool` + `net/http`)

A single `*litert.Runner` or `*litert.CompiledModel` wraps mutable native interpreter state and must execute on only one goroutine at a time. Never share a single `Runner` across concurrent HTTP handlers.

Instead, open one `*litert.Engine` per model and construct a fixed-size `*litert.RunnerPool`. Each slot compiles an independent interpreter while sharing the parent `Engine`'s `Environment` and in-memory `Model` flatbuffer weights, avoiding redundant weight copies in RAM.

See [`examples/serve-http`](https://github.com/vladimirvivien/litert-go/tree/main/examples/serve-http) for a complete, tested standard-library `net/http` implementation.

### Thread & Pool Sizing Guide

Keep total XNNPACK worker threads bounded by available CPU cores so concurrent requests do not thrash scheduler queues:

```text
poolSize * NumThreads <= runtime.GOMAXPROCS(0)
```

| Environment | `GOMAXPROCS` | Low-Latency Profile (fewer parallel calls, faster per-call) | High-Throughput Profile (more concurrency, lower contention) |
| :--- | :---: | :--- | :--- |
| 4-vCPU container | 4 | `pool=1, threads=4` or `pool=2, threads=2` | `pool=4, threads=1` |
| 8-core edge node | 8 | `pool=2, threads=4` | `pool=4, threads=2` |
| 16-vCPU server | 16 | `pool=4, threads=4` | `pool=8, threads=2` |

Tips:

- Start with `pool = max(1, GOMAXPROCS/2)` and `threads = max(1, GOMAXPROCS/pool)` (the default auto-sizing logic in `examples/serve-http`).
- For **GPU-accelerated** services, keep `pool` small (`1`–`2` slots) unless benchmarking proves concurrent queues improve throughput; most discrete and mobile GPUs saturate a single queue quickly and duplicate VRAM allocations per slot.
- Remember that each pool slot allocates its own input/output tensors and scratch arena; inspect RSS after warming every slot when planning container memory limits.

### Backpressure, Deadlines & Status Mapping

Bound request size before decoding JSON or images, and wrap every inference call in a request-scoped `context.WithTimeout` so cancellation covers both waiting for an available pool slot and native inference execution (`LiteRtSetCompiledModelCancellationFunction`):

```go
r.Body = http.MaxBytesReader(w, r.Body, 1<<20) // 1 MiB cap

reqCtx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
defer cancel()

out := make([]float32, outputLen)
err := pool.Do(reqCtx, func(runner *litert.Runner) error {
	if wErr := runner.Input(0).WriteSlice(values); wErr != nil {
		return wErr
	}
	if rErr := runner.Run(reqCtx); rErr != nil {
		return rErr
	}
	return runner.Output(0).ReadSliceInto(out)
})
```

Map runtime errors to clear HTTP status codes so upstream proxies and clients can retry or shed load accurately:

| Error Condition | Recommended HTTP Status | Action |
| :--- | :--- | :--- |
| Invalid JSON, unknown field, wrong tensor length | `400 Bad Request` | Reject immediately before acquiring a pool slot |
| `*http.MaxBytesError` | `413 Request Entity Too Large` | Reject oversized payloads before allocating input slices |
| `context.Canceled` or `litert.ErrCancelled` | `408 Request Timeout` (or `499`) | Client disconnected; pool slot returned cleanly |
| `context.DeadlineExceeded` | `504 Gateway Timeout` | Request timed out waiting for a slot or executing inference |
| `litert.ErrClosed` | `503 Service Unavailable` | Service draining during shutdown |
| Other runtime failure | `500 Internal Server Error` | Log full `*litert.Error` details (`Op`, `Status`, `Msg`) |

### Graceful Shutdown & LIFO Drain

Stop accepting new connections before closing native handles so in-flight `pool.Do` calls finish cleanly:

```go
ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
defer stop()

<-ctx.Done()

shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
defer cancel()
_ = httpSrv.Shutdown(shutdownCtx) // 1. Drain HTTP handlers first.
_ = pool.Close()                  // 2. Close pool slots.
_ = eng.Close()                   // 3. Close model and environment.
```

*(Note: `eng.Close()` also drains and closes derived pools automatically, but closing `pool` explicitly before `eng` keeps teardown order explicit and easier to audit.)*

### Binding High-Level Pipelines to a Pool

For image, video, audio, or embedding HTTP endpoints, pass `*litert.RunnerPool` directly to `pipeline.New` so preprocessing, inference, and postprocessing run concurrently without managing raw tensor buffers:

```go
classify, err := pipeline.New(pool,
	pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
	pipeline.Scores(pipeline.TopK(5)),
)
if err != nil {
	return err
}
preds, err := classify.Run(reqCtx, img)
```

---

## 2. Offline & Container Deployment Packaging

Do not rely on runtime downloads from GCS or Hugging Face inside production containers. Pre-stage pinned, checksum-verified artifacts during the image build and run completely offline via `LITERT_LIB`.

### Runtime Staging Footprint (LiteRT `2.5.0`)

| Staging Mode | CLI / API Option | Approx. Size | When to Use |
| :--- | :--- | :--- | :--- |
| CPU-only core | `libfetch -gpu=false` / `libfetch.WithGPUSupport(false)` | ~9.5 MB (`linux_x86_64`) | Minimal cloud CPU microservices (skips GPU libs and Windows DXC DLLs) |
| Core + GPU (default) | `libfetch` (default) | ~28 MB (`linux_x86_64`), ~19 MB (`macos_arm64`), ~49 MB (`windows_x86_64`) | Desktop apps, GPU-enabled containers, automatic CPU fallback |
| Core + GPU + Vendor NPU | `libfetch -vendor <name>` / `libfetch.WithVendor(...)` | +1–234 MB (depends on vendor) | Targeted NPU hosts (e.g., `intel_openvino`, `qualcomm`, `nvidia`, `apple_coreai`) |

### Multi-Stage `Dockerfile` Pattern

Official Linux `libLiteRt.so` prebuilts link against `glibc` (`libstdc++`/`libm`/`libc`), so use a `glibc`-based runtime image such as `debian:bookworm-slim` rather than `scratch` or Alpine (`musl`).

```dockerfile
FROM golang:1.27-bookworm AS builder
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .

# Compile portable CGO_ENABLED=0 server binary.
RUN CGO_ENABLED=0 go build -trimpath -o /out/serve-http ./examples/serve-http

# Stage pinned LiteRT 2.5.0 CPU-only runtime (drop -gpu=false to include GPU delegate).
RUN go run ./examples/libfetch -dir /out/litert -version 2.5.0 -gpu=false

# Stage pinned .tflite model verified by SHA-256.
ARG MODEL_REF="owner/repo/model.tflite"
ARG MODEL_SHA256="<expected-64-hex-sha256>"
RUN go run ./examples/modelfetch \
    -model "${MODEL_REF}" \
    -dir /out/models \
    -filename model.tflite \
    -sha256 "${MODEL_SHA256}"

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home app

COPY --from=builder /out/serve-http /usr/local/bin/serve-http
COPY --from=builder /out/litert /opt/litert
COPY --from=builder /out/models /opt/models

ENV LITERT_LIB=/opt/litert
USER app
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/serve-http", "-addr", ":8080", "-model", "/opt/models/model.tflite"]
```

*(For GPU containers, omit `-gpu=false` and install the host's Vulkan ICD/userspace runtime libraries such as `libvulkan1`, `libglvnd0`, and vendor ICD drivers; see [Accelerators & Performance](accelerators-and-performance.md).)*

### Air-Gapped Mirrors & Verification

For strictly air-gapped networks, mirror both the LiteRT archive and `.tflite` model on an internal HTTPS artifact host and pin SHA-256 digests:

```bash
go run ./examples/libfetch \
  -url https://artifacts.example.com/litert/litert-2.5.0-linux_x86_64.tar.gz \
  -sha256 "<archive-sha256>" \
  -dir /opt/litert

go run ./examples/modelfetch \
  -model https://artifacts.example.com/models/model.tflite \
  -sha256 "<model-sha256>" \
  -dir /opt/models \
  -filename model.tflite
```

In Go code, `libfetch.Fetch` and `modelfetch.Fetch` validate cached files offline before attempting any network connection; if the directory already holds the verified target and requested tiers, startup succeeds with zero outbound traffic.

---

## 3. Cold-Start Optimization & Compilation Cache Warming

First-run model compilation, shader generation, and XNNPACK weight packing dominate cold-start latency—especially on GPU and NPU delegates.

### Accelerator Cache Configuration Matrix

| Accelerator | Go Options | What Gets Cached |
| :--- | :--- | :--- |
| Common / compiler plugin | `litert.WithCacheDir(dir)` | LiteRT environment-level compiled cache artifacts |
| CPU (XNNPACK) | `litert.CPUOptions{WeightCachePath: "/var/cache/litert/xnnpack.bin"}` | Packed constant weights across restarts (do not combine with `WeightCacheFileDesc`) |
| GPU (WebGPU / OpenCL / Metal) | `litert.GPUOptions{SerializationDir: dir, ModelCacheKey: "model-v1", SerializeProgramCache: new(true)}` | Compiled GPU shader/program binaries (`CacheCompiledProgramsOnly: new(true)` skips extra weight copies) |
| Apple CoreAI | `litert.AppleCoreAIOptions{ModelCacheDir: dir, KeepModelCache: new(true)}` | CoreAI specialized compiled model cache |

Mount the cache directory on a persistent volume keyed by model version and runtime version (invalidate when upgrading either `.tflite` weights or `libLiteRt`).

### Warm Every Pool Slot Before Serving Traffic

Warming a single request through `pool.Do` only exercises one slot. To eliminate tail-latency spikes on the first `N` concurrent requests, acquire all slots once, run a single dummy inference per slot, and release them before opening the listener or marking readiness probes healthy:

```go
func warmPool(ctx context.Context, pool *litert.RunnerPool, poolSize, inputLen int) error {
	runners := make([]*litert.Runner, 0, poolSize)
	defer func() {
		for _, r := range runners {
			pool.Release(r)
		}
	}()

	zeroIn := make([]float32, inputLen)
	for range poolSize {
		r, err := pool.Acquire(ctx)
		if err != nil {
			return err
		}
		runners = append(runners, r)
		if err := r.Input(0).WriteSlice(zeroIn); err != nil {
			return err
		}
		if err := r.Run(ctx); err != nil {
			return err
		}
	}
	return nil
}
```

---

## 4. Observability, Leak Gates & Startup Capability Checks

### Native Handle Leak Gate (`-tags litertprofile`)

Build staging binaries and integration test runs with `-tags litertprofile` to enable `litert.HandleProfile()`, a zero-overhead-when-disabled `*pprof.Profile` registered under:

```text
github.com/vladimirvivien/litert-go/pkg/litert.Handles
```

Track leaks in three places:

1. **Automated tests:** Capture `before := prof.Count()` at test start and assert `prof.Count() == before` in `t.Cleanup` (see `TestLiveServeHTTPConcurrentAndShutdown` in `examples/serve-http/main_test.go`).
2. **Health endpoints:** Expose `prof.Count()` on `/healthz` in staging (as `examples/serve-http` does via `live_handles`) to spot monotonic growth during soak tests.
3. **Stack traces:** Expose `net/http/pprof` on an internal debug listener and fetch `/debug/pprof/github.com/vladimirvivien/litert-go/pkg/litert.Handles?debug=1` to pinpoint unclosed `Engine`, `Runner`, `TensorBuffer`, `Options`, `Event`, or standalone `Profiler` allocations.

### Structured Metrics, Per-Event Profiling & Dispatch Annotations

For latency breakdowns and delegate telemetry beyond `DelegationMetrics()`:

- Enable `RuntimeOptions{EnableProfiling: new(true)}` and call `prof.Events()` to collect per-event records (`Tag`, `Type`, `Source`, `ElapsedTimeUS`, `BeginMemUsage`/`EndMemUsage`). Use `litert.NewProfiler(size)` with `defer prof.Close()` for standalone profiling buffers.
- Wrap inference calls with `cm.StartMetricsCollection(detailLevel)` and `cm.StopMetricsCollection()` to gather typed hardware metrics (`[]litert.Metric`).
- Pass per-signature NPU/delegate hints with `SetDispatchAnnotation` / `DispatchAnnotation` / `RemoveDispatchAnnotation`.

See [`examples/observability`](https://github.com/vladimirvivien/litert-go/tree/main/examples/observability) for a runnable end-to-end demonstration.

### Startup Hardware & Delegation Verification

When requesting `litert.AccelGPU | litert.AccelCPU`, LiteRT transparently falls back to CPU if no GPU driver/ICD is visible or if an op is unsupported. Log runtime capabilities and delegation ratios at startup so silent fallback never goes unnoticed:

```go
if abi, err := litert.RuntimeABIVersion(); err == nil {
	log.Printf("litert abi=%s", abi)
}
if accels, err := eng.Accelerators(); err == nil {
	for _, a := range accels {
		log.Printf("accelerator: %s", a.String())
	}
}
cm := eng.CompiledModel()
full, _ := cm.FullyAccelerated()
nonCPU, _ := cm.NonCPUFullyAccelerated()
if dm, err := cm.DelegationMetrics(); err == nil {
	log.Printf("delegation: fully=%v nonCPU=%v totalNodes=%d accels=%+v",
		full, nonCPU, dm.TotalNodeCount, dm.Accelerators)
}
```

### Structured Native Diagnostics

By default, LiteRT writes C++ warnings and delegate errors directly to `stderr`. To capture native messages programmatically (for structured JSON logs or error responses), opt into buffered error reporting on `Compile` / `Open`:

```go
litert.WithRuntimeOptions(litert.RuntimeOptions{
	ErrorReporterMode: new(litert.ErrorReporterBuffer),
})
```

Then read and clear buffered diagnostics after a failed compile or run:

```go
if msg, err := eng.CompiledModel().Errors(); err == nil && msg != "" {
	log.Printf("litert native error: %s", msg)
	_ = eng.CompiledModel().ClearErrors()
}
```

---

## 5. Reproducible Latency & Throughput Benchmarking

### Methodology Checklist

1. **Pin runtime and hardware:** Record Go version, LiteRT version/ABI, `GOOS/GOARCH`, CPU core count (`GOMAXPROCS`), GPU adapter/driver string, and `-threads`.
2. **Separate warm-up from steady-state:** Always discard initial compilation/shader warm-up iterations (`-warmup 5` minimum; higher for GPU cold runs).
3. **Report distributions, not single averages:** Record `min`, `p50`, `mean`, `p95`, `max`, `inf/sec`, and `DelegatedNodeCount / TotalNodeCount`.
4. **Compare apples-to-apples:** Use identical `.tflite` weights, input shapes, and cache state (note whether measuring cold vs. warm runs).

Run [`examples/benchmark`](https://github.com/vladimirvivien/litert-go/tree/main/examples/benchmark) for end-to-end model latency comparisons:

```bash
# CPU baseline (4 XNNPACK threads)
LITERT_LIB=/opt/litert go run ./examples/benchmark \
  -model /opt/models/model.tflite -warmup 5 -iters 100 -threads 4

# GPU delegate comparison
LITERT_LIB=/opt/litert go run ./examples/benchmark \
  -model /opt/models/model.tflite -warmup 5 -iters 100 -gpu
```

### Zero-Allocation Hot-Loop Verification

Run the package microbenchmarks with `-benchmem` to confirm hot-path calls (`Runner.Run`, `ViewWrite`, `ReadSliceInto`) stay allocation-free (`0 B/op`, `0 allocs/op`) across upgrades:

```bash
LITERT_LIB=/opt/litert go test -run='^$' -bench=. -benchmem -count=5 ./pkg/litert/... ./pkg/pipeline/... > bench-new.txt
benchstat bench-old.txt bench-new.txt
```

For end-to-end serving load tests, benchmark `examples/serve-http` with concurrency matching your target `pool` size and confirm `live_handles` stays flat across sustained load and returns to `0` after graceful shutdown.
