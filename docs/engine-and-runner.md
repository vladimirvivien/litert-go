# Engine & Runner

`litert.Engine` compiles a `.tflite` model into a ready-to-run runtime session, while `litert.Runner` pre-allocates and pins tensor buffers so repeated inference runs execute without steady-state heap allocations.

---

## Opening an Engine

Load a model file from disk with `litert.Open` or from an in-memory slice with `litert.OpenBytes`. Always defer `eng.Close()` to release the compiled model, model flatbuffer, and runtime environment in LIFO order.

```go
eng, err := litert.Open(ctx, "model.tflite",
	litert.WithAutoFetch(),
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
| `WithAutoFetch(opts...)` | Automatically downloads verified LiteRT `2.4.1` libraries via `pkg/libfetch` when `Init` cannot locate an existing runtime (ignored if `WithLibDir` is non-empty). |
| `WithAccelerator(accel)` | Accelerator bitmask (`AccelCPU`, `AccelGPU`, `AccelNPU`, or `AccelGPU | AccelCPU`). Defaults to `AccelCPU`. |
| `WithCPUOptions(cfg)` | Configures XNNPACK / CPU delegate options (`CPUOptions`). |
| `WithGPUOptions(cfg)` | Configures GPU delegate options (`GPUOptions`). |
| `WithRuntimeOptions(cfg)` | Enables profiling, buffered error reporting, and clustering controls (`RuntimeOptions`). |
| `WithEnvOptions(opts...)` | Appends raw `EnvOption` pairs onto the `Environment`. |
| `WithLogSeverity(sev)` | Sets minimum native log level (`LogVerbose`, `LogInfo`, `LogWarning`, `LogError`, `LogFatal`, `LogNone`). |
| `WithCacheDir(dir)` | Sets `EnvCompilerCacheDir` for compiled runtime caches. |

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
* `eng.Signature(key)` looks up a named signature (returning `ErrNotFound` if absent).
* `eng.DefaultSignature()` returns signature `0` or synthesizes one from the main subgraph for classic signatureless `.tflite` models.
* `eng.Metadata(key)` reads embedded metadata entries by key.

### `TensorType` and `Quantization` Helpers

* `tt.IsDynamic()` reports `true` when unranked or containing any negative dimension.
* `tt.NumElements()` computes total elements when statically shaped.
* `tt.ByteSize()` computes total packed byte size for byte-aligned static tensors.
* `sp.Quantization.Type` identifies `QuantNone`, `QuantPerTensor` (`Scale`, `ZeroPoint`), `QuantPerChannel` (`QuantizedDim`, `Scales`, `ZeroPoints`), or `QuantBlockWise`.

---

## One-Shot Inference with `Engine.Run`

`Engine.Run` allocates temporary buffers, copies `NamedInputs`, runs inference, and returns decoded `NamedOutputs` keyed by output tensor name:

```go
outputs, err := eng.Run(ctx, litert.NamedInputs{
	"x": []float32{1, 2, 3, 4},
	"y": []float32{5, 6, 7, 8},
}, litert.WithSignature("serving_default"))
if err != nil {
	return err
}

sums := outputs["sum"].([]float32)
```

Select non-default signatures using `litert.WithSignature(key)` or `litert.WithSignatureIndex(i)`.

**Supported `NamedInputs` / `NamedOutputs` slice types:** `[]float32`, `[]float64`, `[]uint8`, `[]int8`, `[]int16`, `[]uint16`, `[]int32`, `[]uint32`, `[]int64`, `[]uint64`, and `[]bool` (plus caller-managed `*TensorBuffer` inputs and raw `[]byte` fallback outputs for sub-byte or unmapped element types).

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
	if err := litert.WriteSlice(runner.Input(0), inputVec); err != nil {
		return err
	}
	if err := runner.Run(ctx); err != nil {
		return err
	}
	if err := litert.ReadSliceInto(runner.Output(0), out); err != nil {
		return err
	}
}
```

### Selecting Signatures & Dynamic Shapes

Configure `Engine.NewRunner(opts...)` with `RunnerOption` values:

| Option | Effect |
|---|---|
| `WithRunnerSignature(key)` | Binds the runner to named signature `key`. |
| `WithRunnerSignatureIndex(i)` | Binds the runner to zero-based signature index `i`. |
| `WithInputShapes(map[string][]int32)` | Resizes named input tensors before allocating buffers and propagates output shapes. |

```go
runner, err := dynEng.NewRunner(litert.WithInputShapes(map[string][]int32{
	"arg0": {2, 3},
	"arg1": {2, 3},
}))
```

Access bound buffers by position (`runner.Input(i)`, `runner.Output(i)`, `runner.NumInputs()`, `runner.NumOutputs()`) or by tensor name (`runner.InputByName(name)`, `runner.OutputByName(name)`).

### Typed Slice I/O (`pkg/litert`)

`WriteSlice`, `ReadSlice`, and `ReadSliceInto` validate at runtime that the Go element type `T` matches the buffer's `ElementType` and fits within `PackedSize()`:

```go
// Copy a typed Go slice into an input TensorBuffer.
err := litert.WriteSlice(runner.Input(0), []float32{1, 2, 3})

// Copy results into an existing pre-allocated Go slice.
err = litert.ReadSliceInto(runner.Output(0), dst)

// Or allocate a new Go slice matching the buffer's element count.
outSlice, err := litert.ReadSlice[float32](runner.Output(0))
```

The `litert.Element` constraint permits `float32`, `float64`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, and `bool`.

---

## Zero-Copy Host Buffers

When processing large frames or running latency-critical loops, skip copying between Go slices and managed runtime buffers by wrapping 64-byte aligned Go slices directly in `TensorBuffer` handles. See the full runnable example in [`examples/zerocopy/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/main.go):

```go
sig := eng.DefaultSignature()
inSpec, outSpec := sig.Inputs()[0], sig.Outputs()[0]

inElems, _ := inSpec.Type.NumElements()
inByteLen, _ := inSpec.Type.ByteSize()
outElems, _ := outSpec.Type.NumElements()
outByteLen, _ := outSpec.Type.ByteSize()

inBytes := litert.AllocAlignedBytes(int(inByteLen))
outBytes := litert.AllocAlignedBytes(int(outByteLen))

inBuf, err := litert.NewHostBuffer(inSpec.Type, inBytes)
if err != nil {
	return err
}
defer func() { _ = inBuf.Close() }()

outBuf, err := litert.NewHostBuffer(outSpec.Type, outBytes)
if err != nil {
	return err
}
defer func() { _ = outBuf.Close() }()

runner, err := litert.NewRunner(
	eng.CompiledModel(),
	sig.Index(),
	[]*litert.TensorBuffer{inBuf},
	[]*litert.TensorBuffer{outBuf},
)
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

inFloats := unsafe.Slice((*float32)(unsafe.Pointer(&inBytes[0])), inElems)
outFloats := unsafe.Slice((*float32)(unsafe.Pointer(&outBytes[0])), outElems)
for i := range inFloats {
	inFloats[i] = 1.0
}

if err := runner.Run(ctx); err != nil {
	return err
}
fmt.Printf("Zero-copy output %q len=%d first=%.6f\n", outSpec.Name, len(outFloats), outFloats[0])
```

Run it directly against `testdata/simple_l2_norm.tflite`:

```bash
go run ./examples/zerocopy
```

```text
Zero-copy output "tfl.l2_normalization" len=768 first=0.036084
```

`NewHostBuffer` checks `HostMemoryAlignment` (64 bytes) and pins the backing Go slice with `runtime.Pinner` until the buffer (and any `.Duplicate()` clones) close. Always allocate the slice with `litert.AllocAlignedBytes`.

---

## Context Cancellation

Both `Engine.Run`, `CompiledModel.Run`, `CompiledModel.RunAsync`, `Runner.Run`, and `Runner.RunAsync` accept `context.Context`. When `ctx.Done()` is non-nil, `litert` wires cancellation through `context.AfterFunc` into LiteRT's native `LiteRtSetCompiledModelCancellationFunction` callback. When `ctx.Err()` is already cancelled or cancels mid-inference, the call returns an error wrapping `ErrCancelled` (and `context.Canceled`).

Calling `runner.Run(context.Background())` skips callback registration and introduces zero allocations.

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
