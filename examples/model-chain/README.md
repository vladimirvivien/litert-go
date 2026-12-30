# model-chain

Chains two compiled models over a shared `litert.Environment` and `litert.Model` without intermediate host readback, inspecting hardware buffer handles, probing caller-managed async events, and demonstrating explicit `CloneTo` and `CopyBuffer` transfers.

## What this example shows

- Sharing a single `litert.Environment` and `litert.Model` across two compiled stages (`stageA` and `stageB`)
- Passing `stageA`'s output `*litert.TensorBuffer` directly into `stageB` input `0` with `RunAsync` and `Wait(-1)`
- Inspecting intermediate buffer storage metadata (`Type()`, `Offset()`, `HostMemoryAddr()`, and `WebGPUBuffer()`)
- Probing `litert.NewManagedEvent`, checking `Event.Owned()` / `Event.Type()`, and safely calling `Event.Close()` on both caller-owned and borrowed events
- Transferring final results via `CloneTo(env, litert.BufferHostMemory)` and `litert.CopyBuffer(dst, src)`

## Prerequisites

Install Go `1.27` or newer. Uses the committed `testdata/simple_add_dynamic_shape.tflite` fixture by default.

## Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_add_dynamic_shape.tflite` | Path to the dynamic-shape addition `.tflite` model. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |
| `-gpu` | `false` | Request GPU delegation (falls back cleanly to CPU if GPU compilation is unavailable). |

## Run

```sh
go run ./examples/model-chain
go run ./examples/model-chain -gpu
```

## Example output

CPU run:

```text
Accelerator: CPU (fallback=false)
Intermediate buffer: type=host_memory offset=0
Intermediate host address: 0x1f5cfae8c00
Managed event probe: unavailable (litert: LiteRtCreateManagedEvent failed: kLiteRtStatusErrorInvalidArgument (1))
RunAsync: asyncA=false asyncB=false hasOutputEvent=false
Chained output (stageA + bias): [111 122 133 144]
CopyBuffer verified: len=4
```

GPU run (WebGPU):

```text
Accelerator: GPU (fallback=false)
Intermediate buffer: type=webgpu_packed offset=0
Intermediate WebGPU handle: 0x21fc098bae0
Managed event probe: unavailable (litert: LiteRtCreateManagedEvent failed: kLiteRtStatusErrorInvalidArgument (1))
RunAsync: asyncA=true asyncB=true hasOutputEvent=true
Chained output (stageA + bias): [111 122 133 144]
CopyBuffer verified: len=4
```

*(Pointers, adapter details, and `NewManagedEvent` support vary by host and accelerator.)*

## Notes

- To integrate with an existing WebGPU, Metal, OpenCL, EGL, or Vulkan context, pass caller-owned handles via `litert.EnvPtrOption` when creating `Environment` and keep them alive until `Environment` and every derived handle are closed.
- Attaching a caller-owned event via `buf.SetEvent(ev)` transfers ownership to `buf`; subsequent `ev.Close()` calls become safe no-ops.
