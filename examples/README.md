# litert-go Examples

Fourteen runnable CLI programs under `examples/` demonstrate high-level declarative pipelines (`pkg/pipeline`), direct `Engine` / `Runner` execution, zero-copy host buffers, low-level runtime control, video annotation, question answering, and benchmarking with LiteRT `2.4.1`.

## Running examples

Every inference example accepts `-lib <dir>` or reads `LITERT_LIB` to locate the LiteRT shared libraries (`libLiteRt.so`, `libLiteRt.dylib`, or `libLiteRt.dll`). When you omit both `-lib` and `LITERT_LIB`, each program resolves the runtime automatically through `litert.WithAutoFetch()` (or `libfetch.Fetch` in `low-level`).

To run an example directly with automatic download and verification:

```sh
go run ./examples/quickstart
```

To pre-stage the LiteRT `2.4.1` shared libraries once into a local directory and reuse them across commands:

```sh
go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
LITERT_LIB="$PWD/.cache/litert-2.4.1" go run ./examples/quickstart
```

On Windows PowerShell:

```powershell
go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
$Env:LITERT_LIB = "$PWD\.cache\litert-2.4.1"
go run ./examples/quickstart
```

When passing `-lib` on Windows, use an absolute directory path (such as `$PWD\.cache\litert-2.4.1`) or rely on `WithAutoFetch()` so Windows resolves sibling accelerator and shader-compiler DLLs from the same directory.

## High-Level Pipeline Examples (`pkg/pipeline`)

These domain programs use `pipeline.New(...)` over `*litert.Engine` or `*litert.Runner`, reading tensor metadata (`ContentProperties`, normalization, thresholds, embedded labels) automatically and streaming preprocessed data into native buffers. (`embed-search` runs directly against `testdata/simple_l2_norm.tflite`.)

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [classify-image](./classify-image/README.md) | `pipeline.New`, `pipeline.Image(Resize(ResizeCenterCrop))`, `pipeline.Scores(TopK, LabelsFile)` | [main.go](./classify-image/main.go) |
| [detect-objects](./detect-objects/README.md) | `pipeline.New`, `pipeline.Image(Resize(ResizeLetterbox))`, `pipeline.SSD(Threshold, NMS, LabelsFile)` | [main.go](./detect-objects/main.go) |
| [video-annotate](./video-annotate/README.md) | `stdin` `rgb24` -> `stdout` `rgba` filter, `eng.NewRunner()`, `pipeline.New(runner, Image, SSD)`, box overlay | [main.go](./video-annotate/main.go) |
| [classify-audio](./classify-audio/README.md) | `audio.DecodeWAVBytes`, `pipeline.Audio(SampleRate, AutoMel)`, `pipeline.Scores(TopK, ScoreSoftmax)` | [main.go](./classify-audio/main.go) |
| [embed-search](./embed-search/README.md) | `litert.OpenBytes`, `eng.NewRunner()`, `pipeline.New(runner, Vector[float32](), Embedding(L2Normalize()))`, `CosineSimilarity` | [main.go](./embed-search/main.go) |

## Lower-Level Runtime & Custom Multi-Tensor Examples (`pkg/litert`)

These programs demonstrate direct `Engine`, `Runner`, `HostBuffer`, low-level `CompiledModel`/`Environment`, metadata inspection, and custom multi-tensor loops (`bert-qa`) without high-level pipeline wrappers. (`quickstart`, `inspect`, `embed`, `zerocopy`, `low-level`, and `benchmark` run directly against [testdata/](../testdata/README.md) fixtures.)

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [quickstart](./quickstart/README.md) | `litert.Open`, `WithAutoFetch`, `RuntimeABIVersion`, `Engine.Run`, `outputs.FirstSlice[float32]()` | [main.go](./quickstart/main.go) |
| [inspect](./inspect/README.md) | `RuntimeABIVersion`, `Signatures`, quantization, `ParsedMetadata` (`ContentProperties`, `ScoreThresholding`), `ReadAssociatedFiles` | [main.go](./inspect/main.go) |
| [embed](./embed/README.md) | `Engine.Run`, `outputs.FirstSlice[float32]()`, `tensor.L2Normalize`, `tensor.CosineSimilarity` | [main.go](./embed/main.go) |
| [video-frames](./video-frames/README.md) | `vision.FromRGB`, `Preprocess*` (`InterpBilinear`), `Engine.NewRunner`, `buf.WriteSlice`/`buf.ReadSliceInto` | [main.go](./video-frames/main.go) |
| [bert-qa](./bert-qa/README.md) | WordPiece tokenization, sliding windows, HTTP/file `-src`, named tensor binding on `litert.Runner`, `meta.AssociatedFileByType` | [main.go](./bert-qa/main.go) |
| [zerocopy](./zerocopy/README.md) | `AllocHostBuffer[float32]`, `HostBuffer.Buffer`, `litert.NewRunner`, `Runner.Run` | [main.go](./zerocopy/main.go) |
| [low-level](./low-level/README.md) | `Init`, `NewEnvironment`, `Compile`, `ResizeInputNonStrict`, `buf.ViewRead`/`buf.ViewWrite`, `RunAsync` | [main.go](./low-level/main.go) |
| [benchmark](./benchmark/README.md) | `Engine.NewRunner`, warmup and p50/mean/p95 latency, `FullyAccelerated`, `DelegationMetrics` | [main.go](./benchmark/main.go) |

## Runtime Fetcher

| Example | API surface exercised | Source |
| :--- | :--- | :--- |
| [libfetch](./libfetch/README.md) | `libfetch.Fetch`, `WithVersion`, `WithDir`, `WithPlatform`, `WithLogf` | [main.go](./libfetch/main.go) |

## Included test fixtures

Five `<2 KB` `.tflite` models live in [testdata/](../testdata/README.md) for local smoke runs and tests.

| Fixture | Purpose |
| :--- | :--- |
| `testdata/simple_l2_norm.tflite` | Static `[1, 768]` `float32` L2-normalization graph |
| `testdata/reverse_signature_model.tflite` | Multi-input (`x`, `y`) and multi-output (`sum`, `prod`) signature dispatch |
| `testdata/simple_add_dynamic_shape.tflite` | Dynamic-shape addition graph for `WithInputShapes` and `ResizeInputNonStrict` |
| `testdata/simple_quantized_ops.tflite` | Quantized `int16` arithmetic |
| `testdata/mul_quant.tflite` | Quantized multiplication graph |

## Build verification

Compile every example package from the repository root with a single Go command:

```sh
go build ./examples/...
```
