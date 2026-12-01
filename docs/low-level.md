# Low-Level API

Use the low-level types in `pkg/litert` (`Environment`, `Model`, `Options`, `CompiledModel`, `TensorBuffer`, `Event`, and `Profiler`) directly when you need shared environments across multiple models, custom opaque options, explicit dynamic resizing, alignment-matched buffers, or asynchronous execution. See the complete runnable program in [`examples/low-level/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go).

---

## High-Level to Low-Level Mapping

| High-Level Call | Low-Level Equivalent |
|---|---|
| `litert.Open(ctx, path, opts...)` | `litert.Init` + `NewEnvironment` + `OpenModelFromFile` + `NewOptions` + `Compile` |
| `litert.OpenBytes(ctx, data, opts...)` | `litert.Init` + `NewEnvironment` + `OpenModelFromBuffer` + `NewOptions` + `Compile` |
| `eng.DefaultSignature()` / `eng.Signatures()` | `model.DefaultSignature()` / `model.Signatures()` / `model.Subgraph(i)` |
| `eng.Metadata(key)` | `model.Metadata(key)` |
| `eng.Run(ctx, inputs, opts...)` | `cm.CreateInputBuffer` + `cm.CreateOutputBuffer` + `cm.Run` + `Close` |
| `eng.NewRunner(opts...)` | `cm.ResizeInputNonStrict` + `cm.OutputLayouts` + `Create*Buffer` + `NewRunner` |

---

## Resource Ownership & LIFO Closing Order

Every handle owns native memory or pinned Go buffers and exposes `Close()`. Close dependent handles in reverse creation order:

```text
Runner -> TensorBuffer -> CompiledModel -> Options -> Model -> Environment
```

* `Options` can close immediately after `Compile(env, model, opts)` returns.
* `OpenModelFromBuffer(env, data)` pins `data` via `runtime.Pinner` until `model.Close()`. Do not mutate `data` while the model is open.
* `NewHostBuffer(tensorType, data)` pins `data` until the buffer and all handles returned by `buf.Duplicate()` are closed.
* `buf.Event()` returns a borrowed `*Event` owned by `buf`; do not close it independently.

---

## Manual Setup & Custom Opaque Options

Initialize the shared library, build an `Environment`, open a `Model`, attach delegate options (including custom `AddOpaqueOption` TOML payloads), and compile:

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

Add runtime options later on an open `Environment` with `env.AddOptions(overwrite, opts...)`, or query capability flags with `env.SupportsFP16()` and `env.HasGPUEnvironment()`.

---

## Dynamic Input Resizing

Resize input tensors dynamically with `ResizeInput` (for models declaring `-1` dimensions) or `ResizeInputNonStrict` (for models with static shapes), then propagate updated output layouts:

```go
sig, err := model.DefaultSignature()
if err != nil {
	return err
}

dims := []int32{2, 3}
for i := range sig.Inputs() {
	if err := cm.ResizeInputNonStrict(sig.Index(), i, dims); err != nil {
		return err
	}
}

outLayouts, err := cm.OutputLayouts(sig.Index(), len(sig.Outputs()), true)
if err != nil {
	return err
}
inLayout, err := cm.InputLayout(sig.Index(), 0)
if err != nil {
	return err
}
fmt.Printf("in=%v out=%v\n", inLayout.Dimensions, outLayouts[0].Dimensions)
```

---

## Buffer Requirements & Direct `Lock` / `Unlock`

Query hardware buffer size, alignment, and supported storage types before allocating managed or host buffers:

```go
reqs, err := cm.InputBufferRequirements(sig.Index(), 0)
if err != nil {
	return err
}

tt := litert.TensorType{ElementType: litert.ElementFloat32, Shape: []int32{2, 3}}
buf, err := litert.NewBufferFromRequirements(env, tt, reqs)
if err != nil {
	return err
}
defer func() { _ = buf.Close() }()

addr, err := buf.Lock(litert.LockWrite)
if err != nil {
	return err
}
slice := unsafe.Slice((*float32)(addr), 6)
slice[0] = 1.5
if err := buf.Unlock(); err != nil {
	return err
}
```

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

## Run the Repository Example

Run [`examples/low-level`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go) against `testdata/simple_add_dynamic_shape.tflite` to exercise `Init`, `NewEnvironment`, `Compile`, `ResizeInputNonStrict`, `OutputLayouts`, `NewBufferFromRequirements`, `Lock`/`Unlock`, and `RunAsync`:

```bash
go run ./examples/low-level
```

```text
Resolved shapes: in=[2 3] out=[2 3]
RunAsync (async=false) output=[30 32 34 36 38 40]
DelegatedNodes: total=1 accelerators=1
```
