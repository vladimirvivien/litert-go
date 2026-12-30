# Troubleshooting

Common runtime, build, and accelerator errors with their causes and resolutions.

---

## Library Not Found (`loader: library path not set` or `missing library`)

**Symptom.** `litert.Init` or `litert.Open` returns `loader: library path not set (pass dir or set LITERT_LIB)` or `loader: missing library ...`.

**Cause.** No directory was passed to `litert.Init` / `litert.WithLibDir` and `LITERT_LIB` is unset.

**Fix.** Choose one approach:

* Stage libraries programmatically at startup via `libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)` (or a pinned release like `"2.5.0"` or a custom HTTP(S) URL) and pass `litert.WithLibDir(libDir)` to `litert.Open` / `litert.OpenBytes`.
* Download libraries manually via `go run ./examples/libfetch -dir .cache/litert-latest -version latest` and export `LITERT_LIB` or pass `litert.WithLibDir(...)`.

---

## `host buffer must be 64-byte aligned`

**Symptom.** `litert.NewHostBuffer` returns `ErrInvalidArgument` with `"host buffer must be 64-byte aligned (use AllocAlignedBytes)"`.

**Cause.** Standard Go slices (`make([]byte, n)`) do not guarantee 64-byte alignment required by `LiteRtCreateTensorBufferFromHostMemory`.

**Fix.** Allocate typed host buffers with `litert.AllocHostBuffer[T](dims...)` (recommended), or allocate raw 64-byte-aligned backing slices using `litert.AllocAlignedBytes(n)`:

```go
hb, err := litert.AllocHostBuffer[float32](1, 768)
// Or manually:
buf := litert.AllocAlignedBytes(elemCount * 4)
tb, err := litert.NewHostBuffer(tensorType, buf)
```

---

## Element Type or Byte-Length Mismatch on `WriteSlice` / `ReadSlice` / `Engine.Run`

**Symptom.** `WriteSlice`, `ReadSlice`, `ReadSliceInto`, or `Engine.Run` returns `ErrInvalidArgument` reporting a mismatch between tensor element type or packed byte size and your Go slice.

**Cause.** The model input or output tensor uses quantized `uint8`/`int8`/`int16` elements or a different shape than expected.

**Fix.** Run `go run ./examples/inspect -model path/to/model.tflite` to verify exact tensor names, `dtype`, and `shape`, then pass the matching Go slice type (`[]uint8`, `[]int8`, `[]float32`, etc.) or call `eng.NewRunner(litert.WithInputShapes(...))` for dynamic dimensions. For standard image and audio models, `pkg/pipeline` (`pipeline.Image`, `pipeline.Audio`) automatically adapts preprocessing to `uint8`, `int8`, or `float32` tensors.

---

## Unexpected Scores, Normalization, or Missing Labels in `pkg/pipeline`

**Symptom.** `pipeline.Scores` or `pipeline.SSD` returns low or inverted confidence scores, or prints generic fallback labels such as `class_0` and `class_1`.

**Cause.** The `.tflite` model omits `"TFLITE_METADATA"` (`NormalizationStats`, `ScoreThresholding`, or embedded label files), so `pkg/pipeline` falls back to default `[0, 1]` input scaling and index-based label names.

**Fix.** Call `fmt.Println(pipe.Describe())` (or run `go run ./examples/inspect -model path/to/model.tflite`) to inspect resolved tensor shapes, dtypes, normalization provenance, and embedded labels, then supply explicit options where needed:

```go
classify, err := pipeline.New(eng,
	pipeline.Image(
		pipeline.Resize(vision.ResizeCenterCrop),
		pipeline.MeanStd([3]float32{127.5, 127.5, 127.5}, [3]float32{127.5, 127.5, 127.5}),
	),
	pipeline.Scores(pipeline.TopK(5), pipeline.LabelsFile("labels.txt")),
)
```

---

## Dynamic Input Shapes Fail Buffer Allocation

**Symptom.** `NewRunner` or `CreateInputBuffer` fails when opening a model whose signature contains `-1` dimensions (`tt.IsDynamic() == true`).

**Cause.** LiteRT requires concrete input dimensions before computing output layouts and allocating managed buffers.

**Fix.** Supply concrete shapes to `Engine.NewRunner` (or `Engine.NewRunnerPool`) with `litert.WithInputShape` / `litert.WithInputShapes`, or to `pipeline.New` with `pipeline.WithInputShape` / `pipeline.WithInputShapes`:

```go
runner, err := eng.NewRunner(litert.WithInputShape("input", 1, 224, 224, 3))
```

When using the low-level API, call `cm.ResizeInput` (or `cm.ResizeInputNonStrict`) followed by `cm.OutputLayouts(sig, true)` before creating buffers.

---

## GPU Acceleration Falls Back to CPU on Windows

**Symptom.** Running with `litert.AccelGPU` fails GPU delegate initialization or falls back to CPU execution.

**Cause.** Windows WebGPU / Direct3D 12 delegation requires `dxcompiler.dll`, `dxil.dll`, and `libLiteRtWebGpuAccelerator.dll` in the same directory as `libLiteRt.dll`.

**Fix.** Fetch libraries with `pkg/libfetch` (which downloads and SHA-256 verifies DXC DLLs automatically on `windows_x86_64` when `WithGPUSupport` and `WithIncludeDXC` are left at their default `true`), or verify all four DLLs sit together inside `LITERT_LIB`.

---

## Partial WebGPU Delegation Aborts on Complex FFT Ops (YAMNet)

**Symptom.** Running waveform audio models that embed `COMPLEX64` or `RFFT2D` operations (such as `yamnet.tflite`) with `AccelGPU` aborts inside the WebGPU accelerator plugin.

**Cause.** LiteRT `2.5.0+` WebGPU partial delegation does not support graphs containing `COMPLEX64` / `RFFT2D` kernels.

**Fix.** Configure those models with `litert.WithAccelerator(litert.AccelCPU)` or compute STFT log-mel features in Go via `pipeline.Audio(..., pipeline.AutoMel())` / `pipeline.MelConfig(...)` (or directly with `pkg/audio`) before inference.

---

## Windows GPU Execution Crashes Inside Goroutines

**Symptom.** Running GPU-delegated `Engine` creation or inference across unpinned Go goroutines crashes on Windows graphics drivers.

**Cause.** Direct3D 12 / WebGPU thread-local state in native drivers expects affinity to a consistent OS thread across setup and execution.

**Fix.** Call `runtime.LockOSThread()` on the goroutine creating and driving GPU-accelerated `Engine` and `Runner` instances (remembering to unlock on exit).

---

## `ErrClosed` or Unexpected Behavior with `OpenBytes`

**Symptom.** Calls return `litert.ErrClosed`, or inference outputs corrupt results after mutating an input byte slice.

**Cause.** A handle was used after closing a parent resource (`Environment`, `Model`, or `CompiledModel`), or the byte slice passed to `OpenBytes` / `OpenModelFromBuffer` was modified while still pinned.

**Fix.** Close handles strictly in LIFO order (`Runner` → `TensorBuffer` → `CompiledModel` → `Options` → `Model` → `Environment`) and keep slices passed to `OpenBytes` / `OpenModelFromBuffer` immutable until `Close()` finishes.

---

## Missing C API Symbol (`ErrMissingSymbol`)

**Symptom.** A runtime call returns an error wrapping `litert.ErrMissingSymbol`.

**Cause.** The shared library loaded from `LITERT_LIB` is older than LiteRT `2.5.0` or built without a required `LiteRt*` symbol.

**Fix.** Check `litert.RuntimeABIVersion()` and fetch or stage LiteRT `2.5.0+` shared libraries using `examples/libfetch`.

---

## Suppressing Verbose C++ Runtime Logs

**Symptom.** LiteRT prints verbose `INFO` or `WARNING` lines to standard error on startup.

**Cause.** The native logger defaults below `LogError` unless overridden at `Environment` creation.

**Fix.** Pass `litert.WithLogSeverity(litert.LogWarning)` or `litert.WithLogSeverity(litert.LogError)` (or `litert.LogNone`) to `litert.Open` / `litert.OpenBytes`, or set `EnvIntOption(EnvMinLoggerSeverity, int64(LogWarning))` in `NewEnvironment`.

---

## `ErrUnsupported` on Platform-Specific FD, Event, or Hardware Buffer APIs

**Symptom.** Calls to `OpenFD`, `NewEventFromSyncFenceFD`, `Event.SyncFenceFD`, `Event.DupFD`, `NewDMABufBuffer`, `TensorBuffer.DMABuf`, `NewMetalBuffer`, `TensorBuffer.MetalMemory`, or `NewManagedEvent` return errors wrapping `litert.ErrUnsupported`.

**Cause.** Those APIs map directly to OS- or backend-specific native primitives (POSIX file descriptors for `OpenFD`/`SyncFenceFD`, Linux for `DMA-BUF`, Darwin/Apple Silicon for `Metal`, and GPU/NPU delegates for managed sync events).

**Fix.** Guard OS-specific calls by platform (`OpenBytes` is portable across all OSes; use `BufferHostMemory` when DMA-BUF/Metal handles are unavailable) and treat `ErrUnsupported` on `NewManagedEvent` as a signal that the active backend does not support that event type.

---

## `ErrClosed` When Using `TensorBuffer` Outside `CustomOpKernel.Run`

**Symptom.** Reading or writing a `*TensorBuffer` passed to `CustomOpKernel.Run` fails with `litert.ErrClosed` after the callback returns.

**Cause.** LiteRT owns those native buffers only for the duration of the kernel invocation, so `litert-go` invalidates the borrowed Go wrappers immediately when `Run` returns.

**Fix.** Read or copy any needed tensor values into Go-owned slices inside `Run`, and never retain the borrowed `*TensorBuffer` arguments across calls.

---

## Teardown Crash with Shared External GPU Contexts (`EnvPtrOption`)

**Symptom.** Process crashes or driver errors occur during shutdown when using `EnvPtrOption` (WebGPU, Metal, OpenCL, EGL, or Vulkan handles).

**Cause.** The caller destroyed the external GPU device, queue, or context before closing `Environment` and every `Model`, `CompiledModel`, and `TensorBuffer` derived from it.

**Fix.** Keep caller-owned external GPU handles alive until `TensorBuffer.Close()`, `CompiledModel.Close()`, `Model.Close()`, and `Environment.Close()` have all returned.
