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

Query which accelerators are actually registered in the loaded runtime via `eng.Accelerators()` (or `env.Accelerators()` on the low-level API):

```go
accels, err := eng.Accelerators()
if err != nil {
	return err
}
for _, a := range accels {
	fmt.Println(a.String())
}
```

---

## CPU Delegate Options (`CPUOptions`)

Configure `litert.WithCPUOptions(litert.CPUOptions{...})`:

| Field | Type | Effect |
|---|---|---|
| `KernelMode` | `CPUKernelMode` | `KernelDelegate` (`"delegate"`), `KernelBuiltin` (`"builtin"`), or `KernelReference` (`"reference"`). |
| `EnableYNNPACK` | `*bool` | Enables the YNNPACK CPU backend where supported. |
| `NumThreads` | `int` | Worker thread count for XNNPACK execution. |
| `Flags` | `*uint32` | Raw XNNPACK delegate option bitmask. |
| `HintSingleDelegate` | `*bool` | Hints that the entire graph targets a single delegate. |
| `WeightCachePath` | `string` | File path for XNNPACK packed weight caching. |
| `WeightCacheFileDesc` | `*int` | Open file descriptor for XNNPACK packed weight caching (mutually exclusive with `WeightCachePath`). |
| `YNNPACKStaticShape` | `*bool` | Enables YNNPACK static-shape optimizations. |
| `YNNPACKFastMath` | `*bool` | Permits faster approximate math kernels in YNNPACK. |
| `YNNPACKConsistentArithmetic` | `*bool` | Enables consistent arithmetic rounding behavior in YNNPACK. |
| `YNNPACKNoExcessPrecision` | `*bool` | Avoids excess intermediate floating-point precision in YNNPACK. |

---

## GPU Delegate Options (`GPUOptions`)

Configure `litert.WithGPUOptions(litert.GPUOptions{...})` using pointer helpers (e.g., `new(litert.GPUPrecisionFP16)`):

| Field | Type | Effect |
|---|---|---|
| `Backend` | `*GPUBackend` | `GPUBackendAutomatic`, `GPUBackendOpenCL`, `GPUBackendWebGPU`, or `GPUBackendOpenGL`. |
| `Precision` | `*GPUPrecision` | `GPUPrecisionDefault`, `GPUPrecisionFP16`, `GPUPrecisionFP32`, or `GPUPrecisionFP16WithFP32Accum`. |
| `Priority` | `*GPUPriority` | `GPUPriorityDefault`, `GPUPriorityLow`, `GPUPriorityNormal`, or `GPUPriorityHigh`. |
| `WaitType` | `*GPUWaitType` | `GPUWaitDefault`, `GPUWaitPassive`, `GPUWaitActive`, or `GPUWaitDoNotWait`. |
| `BufferStorageType` | `*GPUBufferStorageType` | `GPUStorageDefault`, `GPUStorageBuffer`, or `GPUStorageTexture2D`. |
| `SerializationDir` | `string` | Directory for serialized GPU shader/program caches. |
| `ModelCacheKey` | `string` | Cache key identifying compiled GPU artifacts in `SerializationDir`. |
| `SerializeProgramCache` | `*bool` | Persists compiled GPU shader programs to disk across runs. |
| `CacheCompiledProgramsOnly` | `*bool` | Serializes compiled shaders without packed weights. |
| `ExternalTensorsMode` | `*bool` | Enables zero-copy external tensor sharing for matched tensor names (`ExternalTensorPatterns`). |
| `BufferStorageTensorPatterns` | `[]string` | Tensor name patterns forced to use buffer storage. |
| `PreferredDeviceSubstr` | `string` | Substring matching preferred GPU adapter name. |
| `UseMetalArgumentBuffers` | `*bool` | Enables Metal argument buffers on Apple Silicon. |
| `EnableMetalResidencySet` | `*bool` | Enables Metal residency sets on Apple Silicon (also usable via `WithRunOptions`). |
| `NumThreadsToUpload` / `NumThreadsToCompile` | `*int` | Thread counts for GPU weight upload and shader compilation. |
| `ConvertWeightsOnGPU` / `WaitForWeightsConversion` | `*bool` | Controls GPU-side weight layout conversion. |
| `ProgramCacheFD` / `WeightCacheFD` | `*int` | File descriptors for pre-opened GPU program and weight caches. |
| `UseIRModel` | `*bool` | Uses the IR model lowering path inside the GPU delegate. |
| `EnableFastTuning` | `*bool` | Enables faster GPU kernel tuning during initialization. |
| `EnableOpProfiling` / `EnableOpProfilingDetailedReport` | `*bool` | Enables per-operator GPU profiling and detailed profiling reports. |
| `DebugDelegatePartition` | `*bool` | Enables delegate partition debugging diagnostics. |
| `DebugFirstDelegateNodeIndex` / `DebugLastDelegateNodeIndex` | `*int` | Inclusive node index range (`0 <= first <= last`) restricting GPU delegation for debugging. |
| `PartitionOnly` | `*bool` | Performs GPU partitioning only without full kernel compilation (dry-run). |

---

## Runtime Options (`RuntimeOptions`) & Compiler Cache

Configure general compilation behavior with `litert.WithRuntimeOptions(litert.RuntimeOptions{...})`:

* `EnableProfiling` (`*bool`) — enables LiteRT's native profiler (`CompiledModel.Profiler()`).
* `ErrorReporterMode` (`*ErrorReporterMode`) — `ErrorReporterNone`, `ErrorReporterStderr`, or `ErrorReporterBuffer` (read buffered errors via `CompiledModel.Errors()`).
* `CompressQuantizationZeroPoints` (`*bool`) — optimizes per-channel zero-point storage.
* `DisableDelegateClustering` (`*bool`) — disables delegate graph clustering for debugging.
* `SelectedSignatures` (`[]string`) — restricts compilation to the specified non-empty, unique signature keys (`selected_signature_keys`).

Environment directory helpers for caching and vendor NPU plugin discovery:

* `litert.WithCacheDir(dir)` — sets `EnvCompilerCacheDir` for compiled runtime caches.
* `litert.WithDispatchLibraryDir(dir)` — sets `EnvDispatchLibraryDir` for vendor NPU dispatch library discovery.
* `litert.WithCompilerPluginLibraryDir(dir)` — sets `EnvCompilerPluginLibraryDir` for vendor NPU compiler plugin discovery.

---

## Compiler Options (`CompilerOptions`)

Configure compiler-plugin partitioning and shape specialization with `litert.WithCompilerOptions(litert.CompilerOptions{...})` (or `opts.AddCompilerOptions(...)` on the low-level API):

```go
eng, err := litert.Open(ctx, "model.tflite",
	litert.WithCompilerOptions(litert.CompilerOptions{
		PartitionStrategy:        new(litert.PartitionStrategyAcyclic),
		MaxPartitions:            new(4),
		RejectPartialCompilation: new(true),
	}),
)
```

| Field | Type | Effect |
|---|---|---|
| `PartitionStrategy` | `*PartitionStrategy` | `PartitionStrategyDefault`, `PartitionStrategyWeaklyConnected`, or `PartitionStrategyAcyclic`. |
| `MaxPartitions` | `*int` | Maximum number of delegated partitions (`>= 0`). |
| `RejectPartialCompilation` | `*bool` | Fails compilation if any graph node falls back outside the compiler plugin. |
| `PositionalInputShapes` | `[]PositionalInputShape` | Overrides positional input shapes per signature (`Signature`, `Dims`, allowing `-1` for dynamic dimensions). |
| `TensorInputShapes` | `[]NamedInputShape` | Overrides named tensor input shapes (`Signature`, `Name`, `Dims`, allowing `-1`). |
| `SignatureInputShapes` | `[]NamedInputShape` | Overrides named signature input shapes (`Signature`, `Name`, `Dims`, allowing `-1`). |
| `ShapeSpecializations` | `[]ShapeSpecialization` | Instantiates `SourceSignature` as `NewSignature` with `InputName` fixed to positive `Dims`. |

String tokens reject quotes, apostrophes, backslashes, newlines, carriage returns, and NUL bytes (and `@` in signature keys).

---

## Vendor NPU Options

`litert-go` provides typed option structs for every vendor NPU options schema backed by LiteRT `2.5.0+` prebuilt releases. Pass them via `litert.With<Vendor>Options(...)` on `Open`, `OpenBytes`, `OpenFD`, or `WithPoolCompileOptions`, or attach them directly to `*litert.Options` via `opts.Add<Vendor>Options(...)`:

| Struct & Helper | Opaque Identifier | Target Platforms | Highlights |
|---|---|---|---|
| `AppleCoreAIOptions` / `WithAppleCoreAIOptions` | `"apple_coreai"` | `darwin/arm64` (macOS 27+) | `ComputeUnit` (`Auto`, `CPU`, `GPU`, `NeuralEngine`), `ModelCacheDir`, `KeepModelCache`, `UseRuntimeOwnedBuffers`, `UseBorrowedIO` |
| `IntelOpenVINOOptions` / `WithIntelOpenVINOOptions` | `"intel_openvino"` | `linux/amd64`, `windows/amd64` | `PerformanceMode` (`Latency`, `Throughput`, `CumulativeThroughput`), `EnableWeightSharing`, `DumpOVIRDir`, `ConfigsMap`, per-graph `GraphOverrides` (`IntelOpenVINOWildcardGraphIndex` = `-1` for wildcard `GraphBackend` only) |
| `QualcommOptions` / `WithQualcommOptions` | `"qualcomm"` | `linux/arm64`, `windows/arm64`, `linux/amd64` (AOT), `android/arm64` | `Backend`, `LogLevel`, `Profiling`, `GraphPriority`, HTP/DSP performance modes, PD sessions, `EnableWeightSharing`, `EnableJustInTime`, `DumpTensorIDs`, `TensorDumpDir`, `CustomOpPackage`, `LPAIPrepareConfig` and LPAI tuning, `QNNLibDir`, `DSPSkelDir` |
| `MediaTekOptions` / `WithMediaTekOptions` | `"mediatek"` | `android/arm64`, `linux/amd64` (AOT) | `NeuronSDKVersion`, `GemmaCompilerOptimizations`, option bundles, `PerformanceMode`, `L1CacheOptimizations`, `OptimizationHint` bitmask, `DLADir`, `AOTCompilationOptions`, per-invocation `BoostHint` (`[0, 100]`) |
| `GoogleTensorOptions` / `WithGoogleTensorOptions` | `"google_tensor"` | `android/arm64`, `linux/amd64` (AOT) | `FloatTruncationType`, `Int64ToInt32Truncation`, `Enable4BitCompilation`, `EnableLargeModelSupport`, `ShardingIntensity`, `EnableDynamicRangeQuantization`, `PerformanceMode`, Base64-encoded `OpFiltersProto` / `ExtraOptions`, `InputCoherency` / `OutputCoherency` |

```go
eng, err := litert.Open(ctx, "model.tflite",
	litert.WithAccelerator(litert.AccelNPU|litert.AccelCPU),
	litert.WithDispatchLibraryDir(npuLibDir),
	litert.WithCompilerPluginLibraryDir(npuLibDir),
	litert.WithQualcommOptions(litert.QualcommOptions{
		Backend:            new(litert.QualcommBackendHTP),
		HTPPerformanceMode: new(litert.QualcommHTPPerformanceBurst),
		QNNLibDir:          qnnLibDir,
	}),
)
```

### Apple CoreAI Setup

On macOS 27+ with Apple silicon, stage the opt-in CoreAI plugin and pass `AppleCoreAIOptions`:

```go
npuDir, err := libfetch.Fetch(ctx, "2.5.0",
	libfetch.WithVendor(libfetch.VendorAppleCoreAI),
)
if err != nil {
	return err
}

eng, err := litert.Open(ctx, "model.tflite",
	litert.WithLibDir(npuDir),
	litert.WithAccelerator(litert.AccelNPU|litert.AccelCPU),
	litert.WithDispatchLibraryDir(npuDir),
	litert.WithCompilerPluginLibraryDir(npuDir),
	litert.WithAppleCoreAIOptions(litert.AppleCoreAIOptions{
		ComputeUnit:            new(litert.AppleCoreAIComputeUnitNeuralEngine),
		KeepModelCache:         new(true),
		UseRuntimeOwnedBuffers: new(true),
		UseBorrowedIO:          new(true),
	}),
)
```

Apple CoreAI advertises `IOSurface`-backed tensor buffers identified by `litert.BufferAppleCoreAI` (`102`).

### NVIDIA TensorRT-RTX Setup

LiteRT `2.5.0` does not define a separate NVIDIA opaque options header. Configure NVIDIA TensorRT-RTX execution on `linux/amd64`, `windows/amd64`, and `windows/arm64` by staging the opt-in plugin and passing `AccelNPU` along with library and cache directory options:

```go
npuDir, err := libfetch.Fetch(ctx, "2.5.0",
	libfetch.WithVendor(libfetch.VendorNvidia),
)
if err != nil {
	return err
}

eng, err := litert.Open(ctx, "model.tflite",
	litert.WithLibDir(npuDir),
	litert.WithAccelerator(litert.AccelNPU|litert.AccelCPU),
	litert.WithDispatchLibraryDir(npuDir),
	litert.WithCompilerPluginLibraryDir(npuDir),
	litert.WithCacheDir(cacheDir),
)
```

`pkg/libfetch` stages only LiteRT's own vendor plugin binaries (published with `.so` suffixes even on Windows prefixes). Ensure compatible NVIDIA drivers, CUDA 12/13 runtime libraries, and TensorRT-RTX runtime libraries are installed separately and visible on `PATH` (Windows) or `LD_LIBRARY_PATH` (Linux). Tensor buffers backed by CUDA use `litert.BufferNvidiaCUDA` (`101`).

### Per-Invocation QoS (`WithRunOptions`)

Some vendor and GPU options take effect per inference without recompiling the model. Attach them to a reusable `*litert.Options` handle and pass it via `litert.WithRunOptions(runOpts)` on `Engine.Run` or directly to `Runner.RunWithOptions` / `Runner.RunAsyncWithOptions`:

```go
runOpts, err := litert.NewOptions(litert.AccelNPU)
if err != nil {
	return err
}
defer func() { _ = runOpts.Close() }()

// Per-invocation MediaTek boost hint [0, 100] and preference override.
if err := runOpts.AddMediaTekOptions(litert.MediaTekOptions{
	BoostHint:       new(int32(50)),
	PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed),
}); err != nil {
	return err
}

// Per-invocation Metal residency set toggle on Apple silicon GPU.
if err := runOpts.AddGPUOptions(litert.GPUOptions{
	EnableMetalResidencySet: new(true),
}); err != nil {
	return err
}

out, err := eng.Run(ctx, inputs, litert.WithRunOptions(runOpts))
```

Note that MediaTek models compiled with `MediaTekPerformanceTurboBoost` or `MediaTekPerformanceFastSingleAnswer` clamp `BoostHint` to `100` in NeuronAdapter unless `PerformanceMode` is also overridden (for example to `MediaTekPerformanceSustainedSpeed` or `MediaTekPerformanceLowPower`).

---

## Verified Runtime & Model Provisioning (`pkg/libfetch` & `pkg/modelfetch`)

`pkg/libfetch` downloads LiteRT shared libraries (`libLiteRt`, accelerator libraries, and on `windows/amd64`, DirectX Shader Compiler `dxcompiler.dll` + `dxil.dll`) atomically with streaming MD5/SHA-256 verification. Callers specify the target explicitly: `libfetch.LatestVersion` (`"latest"`), a pinned Google Cloud Storage release (such as `"2.5.0"`), or a full HTTP(S) URL to an archive (`.zip`, `.tar.gz`, `.tgz`) or shared library (`.so`, `.dylib`, `.dll`).

By default, GCS release downloads stage the **core runtime and GPU accelerators** only (skipping optional vendor NPU plugins). Pass `libfetch.WithGPUSupport(false)` to stage only the core runtime (~7–10 MB, also skipping Windows DXC DLLs), or pass repeatable `libfetch.WithVendor(v)` options to opt into vendor NPU plugins (`VendorAppleCoreAI`, `VendorIntelOpenVINO`, `VendorQualcomm`, `VendorNvidia`, `VendorMediaTek`, `VendorGoogleTensor`, `VendorAll`). `WithVendor` fails fast if the requested vendor has no binaries for the target platform and cannot be combined with custom HTTP(S) URLs.

```go
libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion,
	libfetch.WithDir(cacheDir),
	libfetch.WithLogf(func(format string, args ...any) {
		log.Printf(format, args...)
	}),
)

// Core runtime only (CPU-only, no GPU or DXC downloads).
cpuOnlyDir, err := libfetch.Fetch(ctx, "2.5.0", libfetch.WithGPUSupport(false))

// Core + GPU + opt-in vendor NPU plugin.
npuDir, err := libfetch.Fetch(ctx, "2.5.0", libfetch.WithVendor(libfetch.VendorIntelOpenVINO))
```

| Helper / Option (`pkg/libfetch`) | Effect |
|---|---|
| `libfetch.Fetch(ctx, versionOrURL, opts...)` | Downloads and verifies libraries for an explicit GCS release (`"latest"`, `"2.5.0"`) or custom HTTP(S) URL; falls back deterministically to the local cache when GCS is unreachable and the requested target and tiers are already staged. |
| `libfetch.LatestVersion` | `"latest"` (Google's rolling GCS release prefix). |
| `libfetch.DefaultDirFor(ver, plat)` / `DefaultDirForURL(url, plat)` | Resolves default user cache paths (`<UserCacheDir>/litert-go/lib/<ver>/<plat>` or `.../url/<hash>/<plat>`). |
| `libfetch.Platform()` / `PlatformFor(goos, goarch)` | Maps OS/arch pairs to LiteRT bucket names (`linux_x86_64`, `linux_arm64`, `macos_arm64`, `windows_x86_64`, `windows_arm64`, `android_arm64`). |
| `libfetch.WithGPUSupport(enabled)` | Toggles GPU accelerator downloads (default `true`; `false` stages core runtime only and skips Windows DXC DLLs). |
| `libfetch.WithVendor(v)` / `ParseVendor(name)` | Repeatable opt-in vendor NPU plugin selector (`VendorAppleCoreAI`, `VendorIntelOpenVINO`, `VendorQualcomm`, `VendorNvidia`, `VendorMediaTek`, `VendorGoogleTensor`, `VendorAll`). |
| `libfetch.WithDir`, `WithPlatform`, `WithSHA256` | Override output path, target bucket platform, or expected SHA-256 digest (for custom HTTP(S) URLs). |
| `libfetch.WithHTTPClient`, `WithLogf`, `WithIncludeDXC` | Inject custom `*http.Client`, progress logger, or toggle Windows DXC DLL downloads. |

`pkg/modelfetch` downloads and caches `.tflite` models from Hugging Face (`owner/repo/.../model.tflite` or `hf:owner/repo/.../model.tflite`) or any direct HTTP(S) URL with collision-free cache namespacing, HTTP `Range` resume, atomic rename, host-scoped `HF_TOKEN` auth, optional SHA-256 verification, and deterministic offline cache hits:

```go
modelPath, err := modelfetch.Fetch(ctx, "owner/repo/efficientdet_lite0.tflite",
	modelfetch.WithProgress(func(downloaded, total int64, pct float64) {
		log.Printf("%.1f%% (%d/%d bytes)", pct, downloaded, total)
	}),
)
```

| Helper / Option (`pkg/modelfetch`) | Effect |
|---|---|
| `modelfetch.Fetch(ctx, ref, opts...)` | Resolves Hugging Face `owner/repo/.../model.tflite` or direct HTTP(S) URLs into a cached local `.tflite` path. |
| `modelfetch.DefaultCacheDir()` | Returns `LITERT_MODELS_DIR` or `<UserCacheDir>/litert-go/models`. |
| `modelfetch.WithDir`, `WithFilename` | Override destination directory (disabling default namespacing) or filename. |
| `modelfetch.WithSHA256`, `WithSkipIfExists` | Verify SHA-256 on cached and downloaded files, or force remote refresh. |
| `modelfetch.WithAuthToken`, `WithProgress`, `WithTimeout`, `WithHTTPClient` | Configure Bearer auth, progress callbacks, timeout, or custom `*http.Client`. |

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

Enable `RuntimeOptions{EnableProfiling: new(true)}`, retrieve the profiler, and collect both formatted summaries and structured per-event records (`Tag`, `Type`, `StartTimestampUS`, `ElapsedTimeUS`, `BeginMemUsage`/`EndMemUsage`, `Metadata1`/`Metadata2`, and `Source`):

```go
prof, err := eng.CompiledModel().Profiler()
if err != nil {
	return err
}
_ = prof.Start()
_ = runner.Run(ctx)
_ = prof.Stop()

events, err := prof.Events()
for _, ev := range events {
	fmt.Printf("%s [%s/%s]: %d us\n", ev.Tag, ev.Type, ev.Source, ev.ElapsedTimeUS)
}
summary, _ := prof.Summary()
fmt.Println(summary)
```

For standalone profiling buffers outside a `CompiledModel`'s built-in profiler, create a caller-owned profiler with `litert.NewProfiler(size)` (call `defer prof.Close()`, use `prof.SetEventSource(...)`, and pass the target model to `prof.SummaryFor(cm)`).

### Hardware Metrics & NPU Dispatch Annotations

Collect hardware-specific delegate metrics around inference runs with `StartMetricsCollection(detailLevel)` and `StopMetricsCollection()`, which copies typed `litert.Metric` entries (`bool`, `int64`, `float64`, `string`, `uintptr`) into Go memory before destroying the temporary native container:

```go
cm := eng.CompiledModel()
if err := cm.StartMetricsCollection(0); err != nil {
	return err
}
if err := runner.Run(ctx); err != nil {
	return err
}
metrics, err := cm.StopMetricsCollection()
for _, m := range metrics {
	fmt.Println(m.String())
}
```

Attach or inspect per-signature NPU/delegate dispatch annotations via `SetDispatchAnnotation`, `DispatchAnnotation`, and `RemoveDispatchAnnotation` on `*litert.CompiledModel`, `*litert.Engine` (accepting optional `SignatureOption`), or `*litert.Runner`:

```go
_ = eng.SetDispatchAnnotation("accelerator", "npu")
if val, ok, err := eng.DispatchAnnotation("accelerator"); err == nil && ok {
	fmt.Println("dispatch accelerator:", val)
}
_ = eng.RemoveDispatchAnnotation("accelerator")
```

See [`examples/observability`](https://github.com/vladimirvivien/litert-go/tree/main/examples/observability) for a complete runnable program covering `Accelerators()`, `DelegationMetrics()`, `StartMetricsCollection`/`StopMetricsCollection`, `Profiler.Events()`, standalone `NewProfiler`, and dispatch annotations.

### Benchmark Tools & Go Microbenchmarks

Run [`examples/benchmark`](https://github.com/vladimirvivien/litert-go/tree/main/examples/benchmark) to measure warm-up and steady-state `min / p50 / mean / p95 / max` latency on any `.tflite` model:

```bash
go run ./examples/benchmark -model path/to/mobilenet_v2.tflite -warmup 5 -iters 100 -threads 4 [-gpu]
```

Run the Go microbenchmark suite and optional leak profiler against a staged LiteRT `2.5.0` runtime to measure `Runner.Run`, `Runner.RunWithOptions`, `RunnerPool`, `ViewRead`/`ViewWrite`, and compare `Managed` vs `HostBuffer` (`HostZeroCopy`) buffers:

```bash
go run ./examples/libfetch -dir .cache/litert-2.5.0 -version 2.5.0
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -tags litertprofile -race ./...
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -run='^$' -bench=. -benchmem ./pkg/litert/... ./pkg/pipeline/...
```

When sizing a concurrent `eng.NewRunnerPool(size)` for CPU execution, set `WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: k}))` such that `size * k <= runtime.GOMAXPROCS(0)` to avoid XNNPACK thread-pool oversubscription.

---

## Shared GPU Contexts & Multi-Model Chaining

When integrating LiteRT inference into an existing WebGPU, Metal, OpenCL, OpenGL/EGL, or Vulkan rendering/compute pipeline, pass caller-owned handles at environment creation with `litert.EnvPtrOption`:

- WebGPU: `EnvWebGPUDevice`, `EnvWebGPUQueue`, `EnvWebGPUInstance`, optional `EnvWebGPUFlushCallback`.
- Metal: `EnvMetalDevice`, `EnvMetalCommandQueue`.
- OpenCL / EGL: `EnvOpenCLDeviceID`, `EnvOpenCLPlatformID`, `EnvOpenCLContext`, `EnvOpenCLCommandQueue`, `EnvEGLDisplay`, `EnvEGLContext`.
- Vulkan (experimental): `EnvVulkanEnvironment`, `EnvVulkanInstance`, `EnvVulkanPhysicalDevice`, `EnvVulkanDevice`, `EnvVulkanQueue`, and `EnvIntOption(EnvVulkanQueueFamilyIndex, idx)`.

Keep external GPU contexts alive until the `Environment` and all derived handles are closed:

```go
env, err := litert.NewEnvironment(
	litert.EnvPtrOption(litert.EnvWebGPUDevice, wgpuDevicePtr),
	litert.EnvPtrOption(litert.EnvWebGPUQueue, wgpuQueuePtr),
)
```

For multi-stage pipelines sharing an `Environment`, pass Stage A's output `*TensorBuffer` directly into Stage B's input without host round-trips, and use `buf.CloneTo(env, litert.BufferHostMemory)` or `litert.CopyBuffer(dst, src)` when explicit transfers are needed. See [`examples/model-chain`](https://github.com/vladimirvivien/litert-go/tree/main/examples/model-chain) and [Low-Level API](low-level.md) for the complete external buffer interop reference.
