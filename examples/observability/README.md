# observability

Demonstrates LiteRT runtime capability probing, delegation metrics, per-signature NPU dispatch annotations, structured hardware metrics collection, per-event and standalone profiling, buffered native diagnostics, and `-tags litertprofile` handle counting.

## What this example shows

- `litert.RuntimeABIVersion()`, `eng.Accelerators()`, `cm.FullyAccelerated()`, and `cm.DelegationMetrics()`
- `SetDispatchAnnotation`, `DispatchAnnotation`, and `RemoveDispatchAnnotation` round-trips
- `cm.StartMetricsCollection(detailLevel)` and `cm.StopMetricsCollection()` returning typed `[]litert.Metric` values
- Per-event profiling via `prof.Events()` (`Tag`, `Type`, `Source`, `ElapsedTimeUS`) and formatted `prof.Summary()`
- Standalone caller-owned `litert.NewProfiler(size)` with `SetEventSource`, `SummaryFor(cm)`, and `Close()`
- Buffered error diagnostics (`RuntimeOptions{ErrorReporterMode: new(litert.ErrorReporterBuffer)}`) and `litert.HandleProfile()` under `-tags litertprofile`

## Prerequisites

Install Go `1.27` or newer. Uses the committed `testdata/simple_l2_norm.tflite` fixture by default.

## Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `testdata/simple_l2_norm.tflite` | Path to the float32 `.tflite` model file. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |
| `-detail` | `0` | Hardware metrics collection detail level (`>= 0`). |

## Run

```sh
go run -tags litertprofile ./examples/observability
```

## Example output

```text
LiteRT ABI: 1.7.0
Accelerators (2): accelerator[0] (GPU); accelerator[1] (CPU);
FullyAccelerated: false
DelegationMetrics: totalNodes=1 accelerators=1
DispatchAnnotation: workload="observability-demo" (present=true)
Metrics collected: 0
Profiler events: 7
  event[0]: tag="LiteRT::Run[buffer registration]" type=default source=litert elapsed_us=41
  event[1]: tag="AllocateTensors" type=default source=litert elapsed_us=79
  event[2]: tag="invoke" type=general_runtime_instrumentation source=litert elapsed_us=33
  event[3]: tag="Invoke" type=default source=litert elapsed_us=25
  event[4]: tag="L2_NORMALIZATION" type=operator_invoke source=litert elapsed_us=18
...
Standalone profiler: ok
Live native handles (litertprofile): 4
```

*(Accelerator names, timings, and hardware metric counts vary by host and delegate; CPU-only runs typically report `0` hardware metrics while vendor NPU delegates populate typed entries.)*
