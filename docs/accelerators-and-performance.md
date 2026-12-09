# Accelerators & Performance

Configure CPU XNNPACK thread pools, GPU delegates, compiler caches, verified runtime downloads, delegation metrics, and steady-state latency benchmarks.

---

## Selecting Hardware Accelerators

Pass a bitmask of `Accelerator` flags to `litert.WithAccelerator` when calling `litert.Open` or `litert.OpenBytes`:

```go
eng, err := litert.Open(ctx, "mobilenet_v2.tflite",
	litert.WithAccelerator(litert.AccelGPU|litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithGPUOptions(litert.GPUOptions{
		SerializationDir:      cacheDir,
		ModelCacheKey:         "mobilenet-v2",
		SerializeProgramCache: new(true),
	}),
)
```

Combining `litert.AccelGPU | litert.AccelCPU` lets LiteRT delegate GPU-compatible subgraphs to the GPU backend while automatically falling back to CPU XNNPACK for unsupported ops.

Accelerated `*litert.Engine`, `*litert.Runner`, and `*litert.RunnerPool` instances pass directly into `pipeline.New(...)`—switching between CPU, GPU, and NPU backends requires zero changes to your `pkg/pipeline` code:

```go
classify, err := pipeline.New(eng,
	pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
	pipeline.Scores(pipeline.TopK(5)),
)
```

| Flag | Target |
|---|---|
| `AccelCPU` | CPU XNNPACK / builtin runtime (default) |
| `AccelGPU` | GPU delegate (WebGPU / Direct3D 12 on Windows, Metal on macOS, OpenCL / Vulkan / WebGPU on Linux) |
| `AccelNPU` | Hardware NPU dispatch plugin |
| `AccelNone` | No hardware preference |

---

## CPU Delegate Options (`CPUOptions`)

Configure `litert.WithCPUOptions(litert.CPUOptions{...})`:

| Field | Type | Effect |
|---|---|---|
| `KernelMode` | `CPUKernelMode` | `KernelXNNPACK` (`"xnnpack"`), `KernelBuiltin` (`"builtin"`), or `KernelReference` (`"reference"`). |
| `NumThreads` | `int` | Worker thread count for XNNPACK execution. |
| `Flags` | `*uint32` | Raw XNNPACK delegate option bitmask. |
| `HintSingleDelegate` | `*bool` | Hints that the entire graph targets a single delegate. |
| `WeightCachePath` | `string` | File path for XNNPACK packed weight caching. |
| `WeightCacheFileDesc` | `*int` | Open file descriptor for XNNPACK packed weight caching (mutually exclusive with `WeightCachePath`). |

---

## GPU Delegate Options (`GPUOptions`)

Configure `litert.WithGPUOptions(litert.GPUOptions{...})` using pointer helpers (e.g., `new(litert.GPUPrecisionFP16)`):

| Field | Type | Effect |
|---|---|---|
| `Backend` | `*GPUBackend` | `GPUBackendAutomatic`, `GPUBackendOpenCL`, `GPUBackendWebGPU`, or `GPUBackendOpenGL`. |
| `Precision` | `*GPUPrecision` | `GPUPrecisionDefault`, `GPUPrecisionFP16`, or `GPUPrecisionFP32`. |
| `Priority` | `*GPUPriority` | `GPUPriorityDefault`, `GPUPriorityLow`, `GPUPriorityNormal`, or `GPUPriorityHigh`. |
| `WaitType` | `*GPUWaitType` | `GPUWaitDefault`, `GPUWaitPassive`, `GPUWaitActive`, or `GPUWaitDoNotWait`. |
| `BufferStorageType` | `*GPUBufferStorageType` | `GPUStorageDefault`, `GPUStorageBuffer`, or `GPUStorageTexture2D`. |
| `SerializationDir` | `string` | Directory for serialized GPU shader/program caches. |
| `ModelCacheKey` | `string` | Cache key identifying compiled GPU artifacts in `SerializationDir`. |
| `SerializeProgramCache` | `*bool` | Persists compiled GPU shader programs to disk across runs. |
| `CacheCompiledProgramsOnly` | `*bool` | Serializes compiled shaders without packed weights. |
| `ExternalTensorsMode` | `*bool` | Enables zero-copy external tensor sharing for matched tensor names (`ExternalTensorPatterns`). |
| `PreferredDeviceSubstr` | `string` | Substring matching preferred GPU adapter name. |
| `UseMetalArgumentBuffers` | `*bool` | Enables Metal argument buffers on Apple Silicon. |
| `NumThreadsToUpload` / `NumThreadsToCompile` | `*int` | Thread counts for GPU weight upload and shader compilation. |
| `ConvertWeightsOnGPU` / `WaitForWeightsConversion` | `*bool` | Controls GPU-side weight layout conversion. |
| `ProgramCacheFD` / `WeightCacheFD` | `*int` | File descriptors for pre-opened GPU program and weight caches. |

---

## Runtime Options (`RuntimeOptions`) & Compiler Cache

Configure general compilation behavior with `litert.WithRuntimeOptions(litert.RuntimeOptions{...})`:

* `EnableProfiling` (`*bool`) — enables LiteRT's native profiler (`CompiledModel.Profiler()`).
* `ErrorReporterMode` (`*ErrorReporterMode`) — `ErrorReporterNone`, `ErrorReporterStderr`, or `ErrorReporterBuffer` (read buffered errors via `CompiledModel.Errors()`).
* `CompressQuantizationZeroPoints` (`*bool`) — optimizes per-channel zero-point storage.
* `DisableDelegateClustering` (`*bool`) — disables delegate graph clustering for debugging.

Pass `litert.WithCacheDir(dir)` to enable the `Environment` compiler cache (`EnvCompilerCacheDir`).

---

## Verified Runtime Provisioning (`pkg/libfetch`)

`pkg/libfetch` fetches official LiteRT `2.4.1` prebuilt shared libraries (`libLiteRt`, accelerator libraries, and on `windows/amd64`, DirectX Shader Compiler `dxcompiler.dll` + `dxil.dll`) atomically with streaming MD5 and SHA-256 verification.

```go
dir, err := libfetch.Fetch(ctx,
	libfetch.WithVersion("2.4.1"),
	libfetch.WithDir(cacheDir),
	libfetch.WithLogf(func(format string, args ...any) {
		log.Printf(format, args...)
	}),
)
```

| Helper / Option | Effect |
|---|---|
| `libfetch.Fetch(ctx, opts...)` | Downloads and verifies platform shared libraries into target directory (defaults to user cache dir). |
| `libfetch.DefaultVersion` | `"2.4.1"`. |
| `libfetch.DefaultDir()` / `DefaultDirFor(ver, plat)` | Resolves default cache paths (`os.UserCacheDir()/litert-go/lib/<ver>/<plat>`). |
| `libfetch.Platform()` | Maps host `GOOS/GOARCH` to LiteRT bucket names (`linux_x86_64`, `linux_arm64`, `macos_arm64`, `windows_x86_64`, `windows_arm64`). |
| `WithVersion`, `WithDir`, `WithPlatform` | Override release version, output path, or target bucket platform. |
| `WithHTTPClient`, `WithLogf` | Inject custom `*http.Client` or progress logger. |
| `WithIncludeDXC(bool)` | Toggles downloading `dxcompiler.dll` and `dxil.dll` on `windows_x86_64` (enabled by default). |

---

## Measuring Delegation, Profiling & Benchmarks

Inspect hardware delegation after compiling a model via `eng.CompiledModel()`:

```go
cm := eng.CompiledModel()
full, _ := cm.FullyAccelerated()
nonCPU, _ := cm.NonCPUFullyAccelerated()
dm, _ := cm.DelegationMetrics()

fmt.Printf("fully=%v nonCPU=%v totalNodes=%d\n", full, nonCPU, dm.TotalNodeCount)
for _, acc := range dm.Accelerators {
	fmt.Printf("  %s (hw=%d): nodes=%d partitions=%d\n",
		acc.Name, acc.HardwareType, acc.DelegatedNodeCount, acc.PartitionCount)
}
```

### Native Profiler

Enable `RuntimeOptions{EnableProfiling: new(true)}`, retrieve the profiler, and collect per-op summaries:

```go
prof, err := eng.CompiledModel().Profiler()
if err != nil {
	return err
}
_ = prof.Start()
_ = runner.Run(ctx)
_ = prof.Stop()

summary, _ := prof.Summary()
fmt.Println(summary)
```

### Benchmark Tools & Go Microbenchmarks

Run [`examples/benchmark`](https://github.com/vladimirvivien/litert-go/tree/main/examples/benchmark) to measure warm-up and steady-state `min / p50 / mean / p95 / max` latency on any `.tflite` model:

```bash
go run ./examples/benchmark -model path/to/mobilenet_v2.tflite -warmup 5 -iters 100 -threads 4 [-gpu]
```

Run the Go microbenchmark suite and optional leak profiler against a staged LiteRT `2.4.1` runtime to measure `Runner.Run`, `Runner.RunWithOptions`, `RunnerPool`, `ViewRead`/`ViewWrite`, and compare `Managed` vs `HostBuffer` (`HostZeroCopy`) buffers:

```bash
go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
LITERT_LIB="$PWD/.cache/litert-2.4.1" go test -tags litertprofile -race ./...
LITERT_LIB="$PWD/.cache/litert-2.4.1" go test -run='^$' -bench=. -benchmem ./pkg/litert/... ./pkg/pipeline/...
```

When sizing a concurrent `eng.NewRunnerPool(size)` for CPU execution, set `WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: k}))` such that `size * k <= runtime.GOMAXPROCS(0)` to avoid XNNPACK thread-pool oversubscription.
