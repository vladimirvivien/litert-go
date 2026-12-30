# Low-Level API

Use the low-level types in `pkg/litert` (`Environment`, `Model`, `Options`, `CompiledModel`, `TensorBuffer`, `Event`, and `Profiler`) directly when you need shared environments across multiple models, custom opaque options, explicit dynamic resizing, alignment-matched buffers, or asynchronous execution. See the complete runnable program in [`examples/low-level/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go).

---

## High-Level to Low-Level Mapping

`litert-go` spans three composable layers—declarative [`pkg/pipeline`](pipeline.md) workflows, ergonomic `Engine` / `Runner` / `RunnerPool` executors, and direct native runtime handles (`Environment`, `Model`, `CompiledModel`, `TensorBuffer`):

| High-Level Call | Low-Level Equivalent |
|---|---|
| `pipeline.New(exec, in, out)` + `p.Run(ctx, x)` | `Model.ParsedMetadata()` + `eng.Do` / `runner.Run` / `pool.Do` + `TensorBuffer.ViewWrite` / `ViewRead` |
| `litert.Open(ctx, path, opts...)` | `litert.Init` + `NewEnvironment` + `OpenModelFromFile` + `NewOptions` + `Compile` |
| `litert.OpenBytes(ctx, data, opts...)` | `litert.Init` + `NewEnvironment` + `OpenModelFromBuffer` + `NewOptions` + `Compile` |
| `litert.OpenFD(ctx, fd, off, sz, opts...)` | `litert.Init` + `NewEnvironment` + `OpenModelFromFD` + `NewOptions` + `Compile` (Unix) |
| `eng.DefaultSignature()` / `eng.Signatures()` | `model.DefaultSignature()` / `model.Signatures()` / `model.Subgraph(i)` |
| `eng.Metadata(key)` / `eng.ParsedMetadata()` | `model.Metadata(key)` / `model.ParsedMetadata()` |
| `eng.Run(ctx, inputs, opts...)` | `cm.CreateInputBuffers` + `cm.CreateOutputBuffers` + `cm.Run` / `RunWithOptions` + `Close` |
| `eng.NewRunner(opts...)` | `cm.ResizeInputNonStrict` + `cm.OutputLayouts` + `cm.Create*Buffers` + `NewRunner` |
| `eng.NewInputBuffer(name, opts...)` | `cm.CreateInputBufferByName(sigKey, name)` (with `WithSignature` / `WithShape`) |

---

## Resource Ownership & LIFO Closing Order

Every handle owns native memory or pinned Go buffers and exposes `Close()`. Close dependent handles in reverse creation order:

```text
Runner -> TensorBuffer -> CompiledModel -> Options -> Model -> Environment
```

* `Options` can close immediately after `Compile(env, model, opts)` returns; any external tensor bindings registered via `opts.AddExternalTensorBinding(sig, tensor, data)` and custom operator kernels registered via `opts.AddCustomOpKernel(name, version, kernel)` automatically keep their pinned memory and registry entries alive until `CompiledModel.Close()`.
* `OpenModelFromBuffer(env, data)` pins `data` via `runtime.Pinner` until `model.Close()`. Do not mutate `data` while the model is open.
* `NewHostBuffer(tensorType, data)` and `AllocHostBuffer[T](dims...)` pin backing Go memory until the buffer and all handles returned by `buf.Duplicate()` are closed.
* `Event.Close()` destroys only caller-owned events (`NewManagedEvent`, `NewEventFrom*`) and is a safe no-op for borrowed events returned by `buf.Event()`. Calling `buf.SetEvent(ev)` transfers ownership from caller to `buf`, after which `ev.Close()` is a safe no-op.
* External GPU handles supplied via `EnvPtrOption` are caller-owned and must outlive `Environment` and every handle derived from it.

---

## Manual Setup & Custom Opaque Options

Initialize the shared library, build an `Environment`, open a `Model`, attach delegate options (including `AddCompilerOptions`, vendor helpers `AddAppleCoreAIOptions` / `AddIntelOpenVINOOptions` / `AddQualcommOptions` / `AddMediaTekOptions` / `AddGoogleTensorOptions`, or custom `AddOpaqueOption` TOML payloads), and compile:

```go
if err := litert.Init(libDir); err != nil {
	return err
}

env, err := litert.NewEnvironment(
	litert.EnvIntOption(litert.EnvMinLoggerSeverity, int64(litert.LogWarning)),
	litert.EnvStringOption(litert.EnvCompilerCacheDir, cacheDir),
)
if err != nil {
	return err
}
defer func() { _ = env.Close() }()

model, err := litert.OpenModelFromFile(env, modelPath)
if err != nil {
	return err
}
defer func() { _ = model.Close() }()

opts, err := litert.NewOptions(litert.AccelCPU)
if err != nil {
	return err
}
if err := opts.AddCPUOptions(litert.CPUOptions{NumThreads: 4}); err != nil {
	_ = opts.Close()
	return err
}

cm, err := litert.Compile(env, model, opts)
_ = opts.Close()
if err != nil {
	return err
}
defer func() { _ = cm.Close() }()
```

Add runtime options later on an open `Environment` with `env.AddOptions(overwrite, opts...)`, or query capability flags with `env.SupportsFP16()`, `env.HasGPUEnvironment()`, and `env.Accelerators()` (returning `[]AcceleratorInfo` with hardware support bitmasks plus `Name` and `Version` when exported by the loaded runtime).

Symbol loading automatically probes LiteRT's `kLiteRtRuntimeBuiltin` dispatch table (`LiteRtRuntimeCApiStruct`) when its ABI version is recognized and falls back transparently to direct shared-library exports for unslotted, absent, or unrecognized layouts.

---

## Dynamic Input Resizing

Resize input tensors dynamically with `ResizeInput` (for models declaring `-1` dimensions) or `ResizeInputNonStrict` (for models with static shapes), then propagate updated output layouts:

```go
sig, err := model.DefaultSignature()
if err != nil {
	return err
}

dims := tensor.Shape{2, 3}
for i := range sig.Inputs() {
	if err := cm.ResizeInputNonStrict(sig.Index(), i, dims); err != nil {
		return err
	}
}

outLayouts, err := cm.OutputLayouts(sig.Index(), true)
if err != nil {
	return err
}
inLayout, err := cm.InputLayout(sig.Index(), 0)
if err != nil {
	return err
}
fmt.Printf("in=%s out=%s\n", inLayout.Shape, outLayouts[0].Shape)
```

---

## Buffer Allocation, Requirements & Direct `ViewWrite` / `Lock`

Allocate optimal buffers resolved to active post-resize dimensions directly from `CompiledModel` (`cm.CreateInputBuffers`, `cm.CreateOutputBuffers`, `cm.CreateInputBuffer`, `cm.CreateOutputBuffer`, `cm.CreateInputBufferByName`, `cm.CreateOutputBufferByName`), or query hardware requirements explicitly before calling `litert.NewBufferFromRequirements`:

```go
reqs, err := cm.InputBufferRequirements(sig.Index(), 0)
if err != nil {
	return err
}

tt := litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{2, 3}}
buf, err := litert.NewBufferFromRequirements(env, tt, reqs)
if err != nil {
	return err
}
defer func() { _ = buf.Close() }()

// Write directly into mapped memory without unsafe:
if err := buf.ViewWrite(func(dst []float32) error {
	dst[0] = 1.5
	return nil
}); err != nil {
	return err
}
```

Use `buf.Lock(mode)` / `buf.Unlock()` directly when interoperating with raw byte pointers. Vendor/custom buffer requirements in the reserved range use `BufferUserCustom` / `BufferOpenVINO` (`100`), `BufferNvidiaCUDA` (`101`), and `BufferAppleCoreAI` (`102`) through `BufferUserCustomEnd` (`199`), testable via `BufferType.IsUserCustom()`. Note that `-tags litertprofile` enables `litert.HandleProfile()` to detect any leaked native handles before process exit.

---

## Asynchronous Execution & Events

Execute signatures asynchronously via `cm.RunAsync` or `runner.RunAsync`. When the backend executes asynchronously (`async == true`), wait on each output `TensorBuffer` before reading results or writing new inputs:

```go
async, err := cm.RunAsync(ctx, sig.Index(), inBufs, outBufs)
if err != nil {
	return err
}
if async {
	for _, ob := range outBufs {
		// Negative duration waits until completion.
		if err := ob.Wait(-1); err != nil {
			return err
		}
	}
}
```

Check completion without blocking via `has, err := ob.HasEvent()` and `ev, err := ob.Event(); signaled, err := ev.IsSignaled()`. Clear stale events manually with `ob.ClearEvent()`.

Caller-managed events can also be created directly when synchronizing custom or external GPU/NPU workflows:

* `litert.NewManagedEvent(env, typ)` — creates a caller-owned event (`EventTypeSyncFenceFD`, `EventTypeOpenCL`, `EventTypeEGLSyncFence`, `EventTypeEGLNativeSyncFence`, or `EventTypeCustom`).
* `litert.NewEventFromSyncFenceFD(env, fd, ownsFD)` — wraps a POSIX sync fence descriptor (returns `ErrUnsupported` on Windows).
* `litert.NewEventFromOpenCL(env, clEvent)` and `litert.NewEventFromEGLSync(env, eglSync)` — wrap external GPU synchronization handles.
* Inspect or trigger events with `ev.Type()`, `ev.Signal()`, `ev.Wait(timeout)`, `ev.IsSignaled()`, `ev.SyncFenceFD()` / `ev.DupFD()` (Unix), `ev.OpenCLEvent()`, `ev.EGLSync()`, and `ev.CustomNativeEvent()`.
* **Ownership safety:** `ev.Close()` destroys only caller-owned events and is a safe no-op for borrowed events returned by `buf.Event()`. Calling `buf.SetEvent(ev)` transfers ownership from the caller to `buf`, after which `ev.Close()` is a safe no-op and `ev` stays valid as a borrowed view until `buf.ClearEvent()` or `buf.Close()`.

Backends that do not implement managed events or sync fences for a requested `EventType` return `ErrUnsupported`.

To attach per-invocation runtime options without recompiling, pass an optional `*litert.Options` handle to `cm.RunWithOptions(ctx, sigIdx, inBufs, outBufs, runOpts)` or `cm.RunAsyncWithOptions(ctx, sigIdx, inBufs, outBufs, runOpts)`.

---

## File Descriptor Loading & External Tensor Bindings

On Unix platforms, load models directly from an open POSIX descriptor via `litert.OpenModelFromFD(env, fd, offset, size)` (returns `ErrUnsupported` on Windows); LiteRT duplicates the descriptor internally, so you can close the Go `fd` right after construction.

To bind caller-owned constant tensors or external host weights during compilation, register slices via `opts.AddExternalTensorBinding(sigName, tensorName, hostData)` before calling `litert.Compile(env, model, opts)`: `CompiledModel` retains the memory pin until `cm.Close()`, even if `opts.Close()` runs immediately after compilation.

---

## Buffered Runtime Diagnostics

When `RuntimeOptions{ErrorReporterMode: new(litert.ErrorReporterBuffer)}` is enabled during compilation, inspect and clear native diagnostic messages directly from Go:

```go
msg, err := cm.Errors()
if err == nil && msg != "" {
	log.Printf("LiteRT error buffer: %s", msg)
	_ = cm.ClearErrors()
}
```

---

## Metrics, Per-Event Profiling & Dispatch Annotations

- **Structured metrics:** Call `cm.StartMetricsCollection(detailLevel)` before inference and `metrics, err := cm.StopMetricsCollection()` afterward to collect typed `[]litert.Metric` entries.
- **Per-event profiling:** Enable `RuntimeOptions{EnableProfiling: new(true)}`, then call `prof.Events()` to inspect structured `[]litert.ProfiledEvent` records (`Tag`, `Type`, `StartTimestampUS`, `ElapsedTimeUS`, `BeginMemUsage`/`EndMemUsage`, `Source`). Use `litert.NewProfiler(size)` with `defer prof.Close()` and `prof.SummaryFor(cm)` for standalone caller-owned profilers.
- **Dispatch annotations:** Call `SetDispatchAnnotation`, `DispatchAnnotation`, and `RemoveDispatchAnnotation` on `CompiledModel`, `Engine`, or `Runner` to manage per-signature key-value hints for NPU delegates.

See the runnable demo in [`examples/observability`](https://github.com/vladimirvivien/litert-go/tree/main/examples/observability).

---

## Custom Operator Kernels

Implement `litert.CustomOpKernel` to run `.tflite` graphs containing custom operators in Go without CGO. Register the kernel via `litert.WithCustomOpKernel(name, version, kernel)` (for `Open`, `OpenBytes`, `OpenFD`, and `Engine.NewRunnerPool`) or `opts.AddCustomOpKernel(name, version, kernel)` on low-level `*litert.Options`:

```go
type addKernel struct{}

func (addKernel) Init([]byte) error { return nil }
func (addKernel) OutputLayouts(inputs []litert.Layout) ([]litert.Layout, error) {
	return []litert.Layout{inputs[0].Clone()}, nil
}
func (addKernel) Run(inputs, outputs []*litert.TensorBuffer) error {
	a, err := inputs[0].ReadSlice[float32]()
	if err != nil {
		return err
	}
	b, err := inputs[1].ReadSlice[float32]()
	if err != nil {
		return err
	}
	return outputs[0].ViewWrite(func(dst []float32) error {
		for i := range a {
			dst[i] = a[i] + b[i]
		}
		return nil
	})
}
func (addKernel) Close() error { return nil }

eng, err := litert.Open(ctx, "simple_model_custom_op.tflite",
	litert.WithCustomOpKernel("MyCustomOp", 1, addKernel{}),
)
```

Callbacks dispatch through a refcounted handle registry (no raw Go pointers are passed to C), and `TensorBuffer` views passed to `Run` are borrowed for the duration of the call — never retain them after `Run` returns. When sharing a single `CustomOpKernel` across a `RunnerPool`, ensure its methods are goroutine-safe. See the runnable demo in [`examples/custom-op`](https://github.com/vladimirvivien/litert-go/tree/main/examples/custom-op).

---

## External Hardware Buffers, Shared GPU Contexts & Device-Resident Chaining

Share caller-managed external GPU device/queue handles with a LiteRT `Environment` using `litert.EnvPtrOption(tag, ptr)` (`EnvOpenCL*`, `EnvEGL*`, `EnvWebGPU*`, `EnvMetal*`, `EnvVulkan*`; `EnvVulkanQueueFamilyIndex` uses `EnvIntOption`). Callers retain ownership of external device/queue handles and **must** keep them alive until the `Environment` and every `Model`, `CompiledModel`, and `TensorBuffer` derived from it are closed.

Wrap or inspect external zero-copy hardware buffers directly on desktop and edge platforms (non-matching OS backends return `ErrUnsupported`):

- **Constructors:** `NewDMABufBuffer` (Linux), `NewWebGPUBuffer`, `NewWebGPUTexture`, `NewMetalBuffer` (Darwin), `NewOpenCLBuffer`, `NewGLBuffer`, `NewGLTexture`, and `NewCustomHandleBuffer`.
- **Getters:** `buf.HostMemoryAddr()`, `buf.Offset()`, `buf.DMABuf()` (Linux), `buf.WebGPUBuffer()`, `buf.MetalMemory()` (Darwin), `buf.OpenCLMemory()`, `buf.GLBuffer()`, `buf.GLTexture()`, `buf.VulkanMemory()`, and `buf.CustomHandle()`.

To chain two compiled models sharing an `Environment` without host readback, pass Model A's accelerator-resident output `*TensorBuffer` directly as Model B's input buffer, synchronize with `RunAsync` / `Wait(-1)` (or attach a caller-managed `Event` via `SetEvent`), and read back only at the final stage. Use `litert.CopyBuffer(dst, src)` for zero-intermediate-allocation buffer copies and `buf.CloneTo(env, target)` for explicit host/device buffer transfers:

```go
env, _ := litert.NewEnvironment()
defer func() { _ = env.Close() }()
model, _ := litert.OpenModelFromFile(env, "testdata/simple_add_dynamic_shape.tflite")
defer func() { _ = model.Close() }()

opts, _ := litert.NewOptions(litert.AccelGPU)
stageA, _ := litert.Compile(env, model, opts)
stageB, _ := litert.Compile(env, model, opts)
_ = opts.Close()
defer func() {
	_ = stageB.Close()
	_ = stageA.Close()
}()

mid, _ := stageA.CreateOutputBuffers(0)
asyncA, _ := stageA.RunAsync(ctx, 0, inA, mid)
asyncB, _ := stageB.RunAsync(ctx, 0, []*litert.TensorBuffer{mid[0], bias}, outB)
if asyncA || asyncB {
	_ = outB[0].Wait(-1)
}
hostOut, _ := outB[0].CloneTo(env, litert.BufferHostMemory)
defer func() { _ = hostOut.Close() }()
```

See the runnable demo in [`examples/model-chain`](https://github.com/vladimirvivien/litert-go/tree/main/examples/model-chain).

---

## Run the Repository Example

Run [`examples/low-level`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go) against `testdata/simple_add_dynamic_shape.tflite` to exercise `Init`, `NewEnvironment`, `Compile`, `ResizeInputNonStrict`, `OutputLayouts`, `CreateInputBuffers`/`CreateOutputBuffers`, `ViewWrite`/`ViewRead`, and `RunAsync`:

```bash
go run ./examples/low-level
```

```text
Resolved shapes: in=[2, 3] out=[2, 3]
RunAsync (async=false) output=[30 32 34 36 38 40]
DelegatedNodes: total=1 accelerators=1
```
