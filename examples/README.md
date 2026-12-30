# litert-go Examples

Twenty runnable CLI programs under `examples/` demonstrate high-level declarative pipelines (`pkg/pipeline`), direct `Engine` / `Runner` execution, concurrent HTTP serving, Go-backed custom operator kernels, multi-model device-resident chaining, runtime observability/metrics/profiling, runtime and model fetchers (`pkg/libfetch`, `pkg/modelfetch`), zero-copy host buffers, low-level runtime control, video annotation, question answering, and benchmarking with LiteRT `2.5.0+`.

## Running examples

Every inference example accepts `-lib <dir>` or reads `LITERT_LIB` to locate the LiteRT shared libraries (`libLiteRt.so`, `libLiteRt.dylib`, or `libLiteRt.dll`). When both `-lib` and `LITERT_LIB` are omitted, each example calls `libfetch.Fetch(ctx, libfetch.LatestVersion)` explicitly before opening the model. Models must exist locally (or be staged beforehand via `examples/modelfetch` or `modelfetch.Fetch`).

To run an example directly (staging the latest LiteRT runtime via `libfetch.Fetch`):

```sh
go run ./examples/quickstart
```

To pre-stage the LiteRT shared libraries once into a local directory and reuse them across commands:

```sh
go run ./examples/libfetch -dir .cache/litert-latest -version latest
LITERT_LIB="$PWD/.cache/litert-latest" go run ./examples/quickstart
```

On Windows PowerShell:

```powershell
go run ./examples/libfetch -dir .cache/litert-latest -version latest
$Env:LITERT_LIB = "$PWD\.cache\litert-latest"
go run ./examples/quickstart
```

When passing `-lib` on Windows, use an absolute directory path (such as `$PWD\.cache\litert-latest`) or let `libfetch.Fetch` stage the default user cache directory so Windows resolves sibling accelerator and shader-compiler DLLs from the same directory.

## High-Level Pipeline Examples (`pkg/pipeline`)

These domain programs use `pipeline.New(...)` over `*litert.Engine` or `*litert.Runner`, reading tensor metadata (`ContentProperties`, normalization, thresholds, embedded labels) automatically and streaming preprocessed data into native buffers. (`embed-search` runs directly against `testdata/simple_l2_norm.tflite`.)

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [classify-image](./classify-image/README.md) | `pipeline.New`, `pipeline.Image(Resize(ResizeCenterCrop))`, `pipeline.Scores(TopK, LabelsFile)` | [main.go](./classify-image/main.go) |
| [detect-objects](./detect-objects/README.md) | `pipeline.New`, `pipeline.Image(Resize(ResizeLetterbox))`, `pipeline.SSD(Threshold, NMS, LabelsFile)` | [main.go](./detect-objects/main.go) |
| [video-annotate](./video-annotate/README.md) | `stdin` `rgb24` -> `stdout` `rgba` filter, `eng.NewRunner()`, `pipeline.New(runner, Image, SSD)`, box overlay | [main.go](./video-annotate/main.go) |
| [classify-audio](./classify-audio/README.md) | `audio.DecodeWAVBytes`, `pipeline.Audio(SampleRate, AutoMel)`, `pipeline.Scores(TopK, ScoreSoftmax)` | [main.go](./classify-audio/main.go) |
| [embed-images](./embed-images/README.md) | `modelfetch.Fetch`, `eng.NewRunner()`, `pipeline.New(runner, Image(ResizeCenterCrop), Embedding(L2Normalize()))`, `CosineSimilarity` | [main.go](./embed-images/main.go) |
| [embed-search](./embed-search/README.md) | `litert.OpenBytes`, `eng.NewRunner()`, `pipeline.New(runner, Vector[float32](), Embedding(L2Normalize()))`, `CosineSimilarity` | [main.go](./embed-search/main.go) |

## Lower-Level Runtime & Custom Multi-Tensor Examples (`pkg/litert`)

These programs demonstrate direct `Engine`, `Runner`, `HostBuffer`, low-level `CompiledModel`/`Environment`, metadata inspection, and custom multi-tensor loops (`bert-qa`) without high-level pipeline wrappers. (`quickstart`, `inspect`, `embed`, `zerocopy`, `low-level`, and `benchmark` run directly against [testdata/](../testdata/README.md) fixtures.)

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [quickstart](./quickstart/README.md) | `libfetch.Fetch`, `litert.Open`, `RuntimeABIVersion`, `Engine.Run`, `outputs.FirstSlice[float32]()` | [main.go](./quickstart/main.go) |
| [inspect](./inspect/README.md) | `RuntimeABIVersion`, `Accelerators`, `Signatures`, quantization, `ParsedMetadata` (`ContentProperties`, `ScoreThresholding`), `ReadAssociatedFiles` | [main.go](./inspect/main.go) |
| [embed](./embed/README.md) | `Engine.Run`, `outputs.FirstSlice[float32]()`, `tensor.L2Normalize`, `tensor.CosineSimilarity` | [main.go](./embed/main.go) |
| [video-frames](./video-frames/README.md) | `Engine.NewRunner`, `buf.ViewWrite`, `Preprocess*Into` (`InterpBilinear`), `buf.ReadSliceInto` | [main.go](./video-frames/main.go) |
| [bert-qa](./bert-qa/README.md) | WordPiece tokenization, sliding windows, HTTP/file `-src`, named tensor binding on `litert.Runner`, `meta.AssociatedFileByType` | [main.go](./bert-qa/main.go) |
| [zerocopy](./zerocopy/README.md) | `AllocHostBuffer[float32]`, `HostBuffer.Buffer`, `litert.NewRunner`, `Runner.Run` | [main.go](./zerocopy/main.go) |
| [low-level](./low-level/README.md) | `Init`, `NewEnvironment`, `Compile`, `ResizeInputNonStrict`, `buf.ViewRead`/`buf.ViewWrite`, `RunAsync` | [main.go](./low-level/main.go) |
| [benchmark](./benchmark/README.md) | `Engine.NewRunner`, warmup and p50/mean/p95 latency, `FullyAccelerated`, `DelegationMetrics` | [main.go](./benchmark/main.go) |
| [serve-http](./serve-http/README.md) | Concurrent `net/http` server, `Engine.NewRunnerPool`, `pool.Do`, slot warmup, `context.WithTimeout`, `HandleProfile`, graceful shutdown | [main.go](./serve-http/main.go) |
| [custom-op](./custom-op/README.md) | `CustomOpKernel`, `WithCustomOpKernel`, borrowed `TensorBuffer` views, concurrent `RunnerPool`, callback counts | [main.go](./custom-op/main.go) |
| [model-chain](./model-chain/README.md) | Two-stage `Compile` chaining, `RunAsync`, `Event` ownership, `HostMemoryAddr`/`Offset`/`WebGPUBuffer`, `CloneTo`, `CopyBuffer` | [main.go](./model-chain/main.go) |
| [observability](./observability/README.md) | `Accelerators`, `DelegationMetrics`, `StartMetricsCollection`/`StopMetricsCollection`, `Profiler.Events`, `NewProfiler`, dispatch annotations | [main.go](./observability/main.go) |

## Runtime & Model Fetchers

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [libfetch](./libfetch/README.md) | `libfetch.Fetch`, `LatestVersion`, `WithGPUSupport`, `WithVendor`, `WithDir`, `WithPlatform`, `WithSHA256`, `WithLogf` | [main.go](./libfetch/main.go) |
| [modelfetch](./modelfetch/README.md) | `modelfetch.Fetch`, `WithDir`, `WithFilename`, `WithSHA256`, `WithAuthToken`, `WithProgress` | [main.go](./modelfetch/main.go) |

## Included test fixtures

Six `<2 KB` `.tflite` models live in [testdata/](../testdata/README.md) for local smoke runs and tests.

| Fixture | Purpose |
| :--- | :--- |
| `testdata/simple_l2_norm.tflite` | Static `[1, 768]` `float32` L2-normalization graph |
| `testdata/reverse_signature_model.tflite` | Multi-input (`x`, `y`) and multi-output (`sum`, `prod`) signature dispatch |
| `testdata/simple_add_dynamic_shape.tflite` | Dynamic-shape addition graph for `WithInputShapes`, `ResizeInputNonStrict`, and two-stage chaining |
| `testdata/simple_quantized_ops.tflite` | Quantized `int16` arithmetic |
| `testdata/mul_quant.tflite` | Quantized multiplication graph |
| `testdata/simple_model_custom_op.tflite` | Custom operator graph (`MyCustomOp` v1) for `CustomOpKernel` execution |

## Build verification

Compile every example package from the repository root with a single Go command:

```sh
go build ./examples/...
```
