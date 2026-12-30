# Engine & Runner

`litert.Engine` compiles a `.tflite` model into a ready-to-run runtime session, while `litert.Runner` pre-allocates and pins tensor buffers so repeated inference runs execute without steady-state heap allocations.

!!! tip "Using `pkg/pipeline` for everyday vision, audio, and embedding tasks"

    `*litert.Engine`, `*litert.Runner`, and `*litert.RunnerPool` all implement `pipeline.Executor` and plug directly into `pipeline.New(...)` (see the [Pipeline Guide](pipeline.md)). Use the direct `Engine.Run`, `Runner`, and `HostBuffer` APIs documented below when driving custom multi-tensor graphs, dynamic input shapes, or explicit zero-copy memory.

---

## Opening an Engine

Load a local `.tflite` model file from disk with `litert.Open` or from an in-memory slice with `litert.OpenBytes`. Stage the LiteRT runtime beforehand with `libfetch.Fetch` (or set `LITERT_LIB`) and stage remote models beforehand with `modelfetch.Fetch`. Always defer `eng.Close()` to release the compiled model, model flatbuffer, and runtime environment in LIFO order.

```go
libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
if err != nil {
	return err
}

eng, err := litert.Open(ctx, "model.tflite",
	litert.WithLibDir(libDir),
	litert.WithAccelerator(litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithLogSeverity(litert.LogWarning),
)
if err != nil {
	return err
}
defer func() { _ = eng.Close() }()
```

When using `litert.OpenBytes(ctx, modelBytes, opts...)`, LiteRT pins `modelBytes` without copying the flatbuffer. Keep the slice unmodified until `eng.Close()` returns.

### `OpenOption` Reference

| Option | Effect |
|---|---|
| `WithLibDir(dir)` | Directory or file path for `libLiteRt`; overrides `LITERT_LIB`. |
| `WithAccelerator(accel)` | Accelerator bitmask (`AccelCPU`, `AccelGPU`, `AccelNPU`, or `AccelGPU | AccelCPU`). Defaults to `AccelCPU`. |
| `WithCPUOptions(cfg)` | Configures XNNPACK / CPU delegate options (`CPUOptions`). |
| `WithGPUOptions(cfg)` | Configures GPU delegate options (`GPUOptions`). |
| `WithRuntimeOptions(cfg)` | Enables profiling, buffered error reporting, clustering controls, and `SelectedSignatures` (`RuntimeOptions`). |
| `WithCompilerOptions(cfg)` | Configures compiler-plugin partitioning and shape specialization (`CompilerOptions`). |
| `WithAppleCoreAIOptions(cfg)` | Configures Apple CoreAI vendor plugin options (`AppleCoreAIOptions`). |
| `WithIntelOpenVINOOptions(cfg)` | Configures Intel OpenVINO vendor plugin options (`IntelOpenVINOOptions`). |
| `WithQualcommOptions(cfg)` | Configures Qualcomm vendor plugin options (`QualcommOptions`). |
| `WithMediaTekOptions(cfg)` | Configures MediaTek vendor plugin options (`MediaTekOptions`). |
| `WithGoogleTensorOptions(cfg)` | Configures Google Tensor vendor plugin options (`GoogleTensorOptions`). |
| `WithEnvOptions(opts...)` | Appends raw `EnvOption` pairs onto the `Environment` (including `EnvPtrOption` for caller-owned external GPU device/queue handles). |
| `WithLogSeverity(sev)` | Sets minimum native log level (`LogVerbose`, `LogInfo`, `LogWarning`, `LogError`, `LogFatal`, `LogNone`). |
| `WithCacheDir(dir)` | Sets `EnvCompilerCacheDir` for compiled runtime caches. |
| `WithDispatchLibraryDir(dir)` | Sets `EnvDispatchLibraryDir` for vendor NPU dispatch library discovery. |
| `WithCompilerPluginLibraryDir(dir)` | Sets `EnvCompilerPluginLibraryDir` for vendor NPU compiler plugin discovery. |
| `WithExternalTensorBinding(sig, tensor, data)` | Binds caller-owned host bytes directly to a tensor across compilation (`Engine` and `RunnerPool`). |
| `WithCustomOpKernel(name, version, kernel)` | Registers a Go-backed `CustomOpKernel` across compilation (`Engine`, `RunnerPool`, `OpenBytes`, `OpenFD`). |

On Unix platforms, `litert.OpenFD(ctx, fd, offset, size, opts...)` loads a model slice directly from an open file descriptor without keeping the Go descriptor open after construction (`ErrUnsupported` on Windows).

---

## Inspecting Signatures, Shapes & Quantization

Inspect a model's signatures, tensor shapes, element types, quantization parameters, and embedded metadata before constructing inputs:

```go
sig := eng.DefaultSignature()
fmt.Printf("Signature %d %q\n", sig.Index(), sig.Key())

for _, in := range sig.Inputs() {
	n, static := in.Type.NumElements()
	fmt.Printf("  input %q dtype=%s shape=%v static=%v elems=%d\n",
		in.Name, in.Type.ElementType, in.Type.Shape, static, n)
}
```

* `eng.Signatures()` returns every signature defined in the model.
* `eng.Accelerators()` returns the hardware accelerators registered in the engine's `Environment` (`[]AcceleratorInfo`, with `HardwareSupport` plus optional `Name` and `Version`).
* `eng.SetDispatchAnnotation(key, value, opts...)`, `eng.DispatchAnnotation(key, opts...)`, and `eng.RemoveDispatchAnnotation(key, opts...)` (and the corresponding methods on `Runner`) manage per-signature NPU/delegate dispatch hints.
* `eng.Signature(key)` looks up a named signature (returning `ErrNotFound` if absent).
* `eng.DefaultSignature()` returns signature `0` or synthesizes one from the main subgraph for classic signatureless `.tflite` models.
* `sig.InputNames()` / `sig.OutputNames()` return ordered tensor names, `sig.Input(i)` / `sig.Output(i)` look up by index, and `sig.InputSpec(name)` / `sig.OutputSpec(name)` look up by name.
* `sig.String()` and `sp.String()` format signatures and tensor specs concisely (e.g., `serving_default(x: f32[1, 4]) -> (sum: f32[1, 4])`).
* `sig.ValidateInputs(inputs)` validates input keys, element types, element counts, and shapes against `sig`.
* `eng.Metadata(key)` reads raw metadata entries; `eng.ParsedMetadata()` parses `"TFLITE_METADATA"` (including `ContentProperties`, `NormalizationStats`, and `ScoreThresholding`) and hydrates ZIP trailer files; `eng.Labels()` and `eng.AssociatedFile(name)` extract embedded label maps and auxiliary assets directly (with `ModelMetadata.OutputLabels`, `ModelMetadata.Labels`, `ModelMetadata.AssociatedFileByType`, and `ModelMetadata.InputNormalization` helpers).
* `runner.Signature()`, `runner.ParsedMetadata()`, `pool.Signature()`, and `pool.ParsedMetadata()` expose signature and metadata lookup directly on `Runner` and `RunnerPool`.

### `TensorType` and `Quantization` Helpers

* `tt.IsDynamic()` reports `true` when unranked or containing any negative dimension.
* `tt.NumElements()` computes total elements when statically shaped.
* `tt.ByteSize()` computes total packed byte size for byte-aligned static tensors.
* `sp.Quantization.Type` identifies `QuantNone`, `QuantPerTensor` (`Scale`, `ZeroPoint`), `QuantPerChannel` (`QuantizedDim`, `Scales`, `ZeroPoints`), or `QuantBlockWise` (`BlockSize`, `Scales`, `ZeroPoints`).

---

## One-Shot Inference with `Engine.Run`

`Engine.Run` allocates temporary buffers, copies `litert.Inputs`, runs inference, and returns a `*litert.Outputs` bundle containing decoded slices plus resolved post-inference shapes:

```go
outputs, err := eng.Run(ctx, litert.Inputs{
	"x": []float32{1, 2, 3, 4},
	"y": []float32{5, 6, 7, 8},
}, litert.WithSignature("serving_default"))
if err != nil {
	return err
}

sums, err := outputs.Slice[float32]("sum")
if err != nil {
	return err
}
```

For single-output models, `outputs.FirstSlice[T]()` or `outputs.FirstTensor[T]()` extracts the sole output directly without specifying a tensor name. Multi-output and metadata methods include `outputs.Tensor[T](name)`, `outputs.Strings(name)` (`ElementString`), `outputs.Bytes(name)`, `outputs.Any(name)`, `outputs.Shape(name)`, and `outputs.ElementType(name)`.

Passing a `tensor.Tensor[T]` inside `litert.Inputs` validates static dimensions or triggers automatic dynamic resizing before execution. Select non-default signatures using `litert.WithSignature(key)` or `litert.WithSignatureIndex(i)`, or pass per-invocation options via `litert.WithRunOptions(opts)`.

**Supported `Inputs` / `*Outputs` element types:** `float32`, `float64`, `tensor.Float16`, `tensor.BFloat16`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `bool`, `string` (`[]string`), shaped `tensor.Tensor[T]`, caller-managed `*TensorBuffer` inputs, and raw `[]byte` fallback outputs for unmapped or sub-byte types.

---

## Reusable Inference with `Runner`

For video streams, audio windows, or tight serving loops, `Engine.NewRunner()` allocates input and output `TensorBuffer` handles once and pins the FFI argument slots at construction. Repeated calls to `runner.Run(context.Background())` execute with **0 heap allocations per call**.

```go
runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

out := make([]float32, outElems)
for _, inputVec := range batches {
	if err := runner.Input(0).WriteSlice(inputVec); err != nil {
		return err
	}
	if err := runner.Run(ctx); err != nil {
		return err
	}
	if err := runner.Output(0).ReadSliceInto(out); err != nil {
		return err
	}
}
```

For scoped single-shot reusable-runner execution with guaranteed cleanup, call `eng.Do(ctx, func(r *litert.Runner) error { ... }, opts...)`.

### Selecting Signatures & Dynamic Shapes

Configure `Engine.NewRunner(opts...)` with unified `RunnerOption` values:

| Option | Effect |
|---|---|
| `WithSignature(key)` | Binds the runner to named signature `key`. |
| `WithSignatureIndex(i)` | Binds the runner to zero-based signature index `i`. |
| `WithInputShapes(map[string]tensor.Shape)` | Resizes named input tensors before allocating buffers and propagates output shapes. |

```go
runner, err := dynEng.NewRunner(
	litert.WithInputShape("arg0", 2, 3),
	litert.WithInputShape("arg1", 2, 3),
)
```

For multi-input maps, pass `litert.WithInputShapes(map[string]tensor.Shape{...})`. After resizing, `runner.Signature()` reports the resolved concrete input and output shapes so `pipeline.New(runner, ...)` can bind directly against resized dynamic models.

Access bound buffers by position (`runner.Input(i)`, `runner.Output(i)`, `runner.NumInputs()`, `runner.NumOutputs()`) or by tensor name (`runner.InputByName(name)`, `runner.OutputByName(name)`). To pass per-invocation options without allocating, call `runner.RunWithOptions(ctx, opts)` or `runner.RunAsyncWithOptions(ctx, opts)`.

### Typed Slice, Shaped Tensor & In-Place View I/O

Generic methods on `*TensorBuffer` (`WriteSlice`, `ReadSlice`, `ReadSliceInto`, `WriteTensor`, `ReadTensor`, `ViewWrite`, and `ViewRead`) validate at runtime that Go element type `T` matches the buffer's `ElementType` and size:

```go
// Copy a typed Go slice into an input TensorBuffer.
err := runner.Input(0).WriteSlice([]float32{1, 2, 3})

// Or map native buffer memory directly without copying via a scoped view.
err = runner.Input(0).ViewWrite(func(dst []float32) error {
	dst[0], dst[1], dst[2] = 1, 2, 3
	return nil
})

// Copy results into an existing pre-allocated Go slice.
err = runner.Output(0).ReadSliceInto(dst)

// Or allocate a shaped tensor.Tensor[T] with resolved runtime dimensions.
ten, err := runner.Output(0).ReadTensor[float32]()
```

The `litert.Element` (`tensor.Scalar`) constraint permits `float32`, `float64`, `tensor.Float16`, `tensor.BFloat16`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, and `bool`. String tensors use `buf.WriteStrings` and `buf.ReadStrings`.

---

## Zero-Copy Host Buffers

When processing large frames or running latency-critical loops, allocate 64-byte-aligned Go memory paired with a typed slice view via `litert.AllocHostBuffer[T]`, skipping copies into managed runtime memory and requiring no `unsafe` in application code. See [`examples/zerocopy/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/main.go):

```go
sig := eng.DefaultSignature()
inSpec, _ := sig.Input(0)
outSpec, _ := sig.Output(0)

inHost, err := litert.AllocHostBuffer[float32](inSpec.Type.Shape...)
if err != nil {
	return err
}
defer func() { _ = inHost.Close() }()

outHost, err := litert.AllocHostBuffer[float32](outSpec.Type.Shape...)
if err != nil {
	return err
}
defer func() { _ = outHost.Close() }()

runner, err := litert.NewRunner(
	eng.CompiledModel(),
	sig.Index(),
	[]*litert.TensorBuffer{inHost.Buffer()},
	[]*litert.TensorBuffer{outHost.Buffer()},
)
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

for i := range inHost.Data() {
	inHost.Data()[i] = 1.0
}

if err := runner.Run(ctx); err != nil {
	return err
}
fmt.Printf("Zero-copy output %q len=%d first=%.6f\n",
	outSpec.Name, len(outHost.Data()), outHost.Data()[0])
```

Run it directly against `testdata/simple_l2_norm.tflite`:

```bash
go run ./examples/zerocopy
```

```text
Zero-copy output "tfl.l2_normalization" len=768 first=0.036084
```

`AllocHostBuffer[T]` also exposes `.Tensor()` returning a zero-copy `tensor.Tensor[T]` aliasing `Data()`. For custom byte layouts, allocate manually with `litert.AllocAlignedBytes` and wrap with `litert.NewHostBuffer(tensorType, raw)` (which enforces 64-byte `HostMemoryAlignment` and pins backing memory until the buffer and any `.Duplicate()` clones close).

---

## Concurrent Inference with `RunnerPool`

A single `Runner` or `CompiledModel` owns mutable native interpreter state and should only execute on one goroutine at a time. For concurrent request serving, call `eng.NewRunnerPool(size, opts...)` to build a fixed-size pool of independent `CompiledModel` and `Runner` slots that share the parent `Engine`'s `Model` weights and `Environment`:

```go
pool, err := eng.NewRunnerPool(4,
	litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2})),
)
if err != nil {
	return err
}
defer func() { _ = pool.Close() }()

// Bind high-level pipelines onto a pool for concurrent goroutine execution:
classify, err := pipeline.New(pool,
	pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
	pipeline.Scores(pipeline.TopK(5)),
)
if err != nil {
	return err
}
preds, err := classify.Run(ctx, img)

// Or lease a pre-bound Runner safely inside a scoped closure:
err = pool.Do(ctx, func(r *litert.Runner) error {
	if err := r.Input(0).WriteSlice(inputVec); err != nil {
		return err
	}
	return r.Run(ctx)
})

// Or run thread-safe named inference (automatically adapting to dynamic shapes):
outputs, err := pool.Run(ctx, litert.Inputs{"x": shapedInput})
```

* Use `Acquire`/`Release` or `Do` on statically shaped (or pre-configured `WithInputShapes`) pools for zero-allocation execution. For dynamic-shape pools, pass per-call `litert.WithInputShape` / `litert.WithInputShapes` options to `pool.Do(ctx, fn, opts...)` or `pool.Run(ctx, inputs, opts...)`.
* `WithPoolCompileOptions` accepts `litert.CompileOption` values (`WithAccelerator`, `WithCPUOptions`, `WithGPUOptions`, `WithRuntimeOptions`, `WithCompilerOptions`, `WithAppleCoreAIOptions`, `WithIntelOpenVINOOptions`, `WithQualcommOptions`, `WithMediaTekOptions`, `WithGoogleTensorOptions`, `WithExternalTensorBinding`, `WithCustomOpKernel`). When setting per-slot CPU thread counts, size `poolSize * NumThreads <= runtime.GOMAXPROCS(0)` to avoid XNNPACK thread-pool oversubscription.
* Calling `eng.Close()` cleanly drains and closes all active `RunnerPool` instances derived from `eng`.

---

## Embedded Metadata & Associated Files

Read embedded TFLite metadata (`"TFLITE_METADATA"`) and trailing ZIP archive entries without external dependencies:

```go
meta, err := eng.ParsedMetadata()
if err == nil {
	fmt.Printf("Model %s (%s)\n", meta.Name, meta.Version)
	for _, out := range meta.Outputs {
		for _, af := range out.AssociatedFiles {
			fmt.Printf("File %s [%s]: %d bytes\n", af.Name, af.Type, len(af.Data))
		}
	}
}

labels, err := litert.ReadLabels("classifier.tflite", "labels.txt")
```

Package-level helpers `ReadAssociatedFiles(path)`, `ReadAssociatedFilesBytes(data)`, `ReadLabels(path, name)`, and `ParseModelMetadata(flatbuf)` work without compiling an `Engine`, returning errors matching `ErrNotFound` when no ZIP trailer is present and `ErrInvalidFlatbuffer` on corrupt metadata buffers.

---

## Context Cancellation & Leak Profiling

Both `Engine.Run`, `RunnerPool.Run`, `CompiledModel.Run`, `CompiledModel.RunAsync`, `Runner.Run`, and `Runner.RunAsync` accept `context.Context`. When `ctx.Done()` is non-nil, `litert` wires cancellation through `context.AfterFunc` into LiteRT's native `LiteRtSetCompiledModelCancellationFunction` callback. When `ctx.Err()` is already cancelled or cancels mid-inference, the call returns an error wrapping `ErrCancelled` (and `context.Canceled`).

Calling `runner.Run(context.Background())` skips callback registration and introduces zero allocations.

Build or test with `-tags litertprofile` to enable `litert.HandleProfile()`, a `*pprof.Profile` tracking every live native handle (`Environment`, `Model`, `CompiledModel`, `TensorBuffer`, `Runner`, `RunnerPool`, `Options`, `Event`, and standalone `Profiler`) with allocation stack traces for leak detection (zero overhead in default builds).

---

## Error Handling & Sentinels

LiteRT errors return `*litert.Error` containing `Op`, native `Status`, `Sentinel`, `Msg`, and `Cause`. Match failures portably using `errors.Is`:

| Sentinel | Matches Native Status |
|---|---|
| `ErrClosed` | Closed or uninitialized Go handle |
| `ErrInvalidArgument` | `StatusErrorInvalidArgument` |
| `ErrMemoryAllocation` | `StatusErrorMemoryAllocationFailure` |
| `ErrRuntimeFailure` | `StatusErrorRuntimeFailure` |
| `ErrMissingInputTensor` | `StatusErrorMissingInputTensor` |
| `ErrUnsupported` | `StatusErrorUnsupported` |
| `ErrNotFound` | `StatusErrorNotFound` |
| `ErrTimeout` | `StatusErrorTimeoutExpired` |
| `ErrWrongVersion` | Runtime / compiler / bytecode version mismatch |
| `ErrCancelled` | `StatusCancelled` |
| `ErrFileIO` / `ErrInvalidFlatbuffer` | File I/O or malformed `.tflite` flatbuffer |
| `ErrDynamicLoading` / `ErrMissingSymbol` | Shared library load failure or missing C symbol |
| `ErrCompilation` / `ErrShapeInference` | Accelerator compilation or shape inference error |
