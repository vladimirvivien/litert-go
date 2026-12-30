# litert-go

[![CI](https://github.com/vladimirvivien/litert-go/actions/workflows/ci.yml/badge.svg)](https://github.com/vladimirvivien/litert-go/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/vladimirvivien/litert-go.svg)](https://pkg.go.dev/github.com/vladimirvivien/litert-go)

`litert-go` brings Google's **[LiteRT](https://ai.google.dev/edge/litert)** ([GitHub](https://github.com/google-ai-edge/LiteRT))—Google's on-device runtime for high-performance ML deployment on edge platforms and successor to TensorFlow Lite—natively into Go. Build self-contained, portable Go programs (`CGO_ENABLED=0`) with local `.tflite` inference for image classification, object detection, video analysis, audio tagging, vector embeddings, and custom ML graphs across CPU (XNNPACK), GPU (ML Drift), and unified NPU hardware.

Generative `.litertlm` LLM orchestration lives separately in [litertlm-go](https://github.com/vladimirvivien/litertlm-go).

**Documentation:** [vladimirvivien.github.io/litert-go](https://vladimirvivien.github.io/litert-go/)

## Installation

Requires Go `1.27+`. Add the module (or `.../pkg/litert`) and tidy after adding package imports:

```sh
go get github.com/vladimirvivien/litert-go@latest
```

## Runtime Baseline

`litert-go` targets official **LiteRT `2.5.0+`** prebuilt shared libraries (`libLiteRt`) loaded dynamically at runtime via `jupiterrider/ffi` and `purego`. Supported desktop and edge platforms include `linux/amd64`, `linux/arm64`, `darwin/arm64`, `windows/amd64`, and `windows/arm64`.

Runtime shared libraries are staged explicitly with `libfetch.Fetch(ctx, libfetch.LatestVersion)` (or a pinned release like `"2.5.0"` or a custom HTTP(S) URL), prefetched via `examples/libfetch`, or located via `LITERT_LIB` or `litert.WithLibDir(...)`. GCS fetches stage the core runtime and GPU accelerators by default; pass `libfetch.WithGPUSupport(false)` for CPU-only staging or repeatable `libfetch.WithVendor(...)` options for opt-in vendor NPU plugins. `.tflite` models are loaded from local disk or memory—or downloaded and cached beforehand via `modelfetch.Fetch(ctx, ref)` from Hugging Face (`owner/repo/model.tflite`) or any HTTP(S) URL.

### Toolchain & Runtime Compatibility Policy

- **Go toolchain**: `go.mod` specifies a minor-only `go X.Y` directive (`go 1.27`) so builds and CI resolve the latest Go patch release automatically without churn. The module tracks the latest two supported Go minor releases as newer minors ship.
- **LiteRT runtime**: Targets LiteRT `2.5.0+` (`2.x`). CI runs integration checks against pinned `2.5.0` prebuilts on every push and pull request, plus a scheduled weekly drift check against Google's rolling `latest` prebuilt release.
- **Dependencies & security hygiene**: Root `go.mod` allows only `github.com/ebitengine/purego` and `github.com/jupiterrider/ffi` as direct dependencies, enforced in CI alongside `govulncheck` vulnerability scanning and scheduled fuzzing across ABI codecs, string tensors, option serialization, metadata/ZIP/WAV parsers, and vision preprocessing.

## Quickstart

`libfetch.Fetch` stages the LiteRT shared runtime and `modelfetch.Fetch` downloads and caches `.tflite` models from Hugging Face or HTTP(S) URLs. `litert.Open` loads local `.tflite` files and compiles them into an `Engine`. Bind high-level pipelines with `pkg/pipeline` for everyday vision, audio, and embedding tasks, or drive `Engine.Run`, reusable `Runner` buffers, `RunnerPool`, and low-level runtime handles directly when you need explicit tensor control.

### High-Level Classification Pipeline (`pkg/pipeline`)

`pipeline.New` reads model tensor shapes, element dtypes, and embedded `TFLITE_METADATA` (normalization stats, thresholds, label files) automatically and writes preprocessed pixels directly into mapped tensor buffers:

```go
package main

import (
	"context"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/modelfetch"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func classify(ctx context.Context, modelRef, imagePath string) error {
	rawImg, err := os.ReadFile(imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
	}

	libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
	if err != nil {
		return err
	}
	modelPath, err := modelfetch.Fetch(ctx, modelRef)
	if err != nil {
		return err
	}

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	pipe, err := pipeline.New(eng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(5)),
	)
	if err != nil {
		return err
	}

	results, err := pipe.Run(ctx, img)
	if err != nil {
		return err
	}
	for _, top := range results {
		fmt.Printf("%s: %.4f\n", top.Label, top.Score)
	}
	return nil
}
```

### Zero-Allocation Streaming Loop (`pkg/litert`)

For direct buffer control over multi-tensor graphs, video frames, or sliding token windows, `Engine.NewRunner` allocates input and output `TensorBuffer` handles once and exposes Go 1.27 generic I/O methods directly on `*TensorBuffer`:

```go
runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

out := make([]float32, outCount)
for _, frame := range frames {
	if err := runner.Input(0).WriteSlice(frame); err != nil {
		return err
	}
	if err := runner.Run(ctx); err != nil {
		return err
	}
	if err := runner.Output(0).ReadSliceInto(out); err != nil {
		return err
	}
	_ = tensor.Argmax(out)
}
```

For zero-copy host buffers without copying into managed runtime memory, allocate 64-byte-aligned backing storage with `litert.AllocHostBuffer[T]` and bind `h.Buffer()` directly to `litert.NewRunner`, or map managed buffers in-place with `buf.ViewRead` / `buf.ViewWrite`. For concurrent server workloads, `eng.NewRunnerPool(size)` manages isolated per-slot interpreters (and works directly with `pipeline.New`).

Built-in `.tflite` metadata and trailing ZIP archives can be inspected directly via `eng.ParsedMetadata()`, `eng.Labels()`, `eng.AssociatedFile(name)`, `litert.ReadAssociatedFiles(path)`, and `litert.ReadLabels(path, name)`.

## Package Map

| Package | Responsibility |
| :--- | :--- |
| `internal/capi` | Lazy FFI symbol binding, ABI layout codecs, memory pinning helpers |
| `pkg/loader` | Cross-platform shared library discovery (`LITERT_LIB`) and Windows DLL path configuration |
| `pkg/libfetch` | Streaming MD5/SHA-256 verified downloader for LiteRT prebuilt runtimes (modular core + GPU default staging, opt-in vendor NPU plugins via `WithGPUSupport`/`WithVendor`, custom HTTP(S) URLs, and DXC) |
| `pkg/modelfetch` | Cached, resumable `.tflite` model downloader for Hugging Face (`owner/repo/model.tflite`) and HTTP(S) URLs |
| `pkg/litert` | `Engine`, `Runner`, `RunnerPool`, `HostBuffer[T]`, `Environment`, `Model`, `CompiledModel`, `TensorBuffer`, `Event`, `CustomOpKernel`, `Profiler`, `Metric`, chaining, metadata |
| `pkg/pipeline` | Declarative, metadata-driven `Pipeline[In, Out]` with functional options over `Engine`, `Runner`, and `RunnerPool` |
| `pkg/tensor` | `Shape` descriptors, `Float16`/`BFloat16`, shaped `Tensor[T]`, `uint8`/`int8` quantization, `Softmax`, `Argmax`, `TopK`, `L2Normalize`, `CosineSimilarity`, `NMS` |
| `pkg/vision` | JPEG/PNG decode, raw RGB/RGBA/YCbCr420 video adapters, zero-copy `Preprocess*Into`, grayscale/resize/letterbox/center-crop, `CropBox`, Top-K/detection/mask helpers |
| `pkg/audio` | RIFF/WAVE decoding (PCM8/16/24/32 and float32), mono downmix, linear resampling, configurable STFT + log-mel extraction |

## Examples

See [examples/README.md](./examples/README.md) for setup instructions, flags, and sample outputs. All sample programs compile with `go build ./...`:

### High-Level Pipelines (`pkg/pipeline`)

| Command | Description |
| :--- | :--- |
| [`examples/classify-image`](./examples/classify-image/README.md) | Declarative `pipeline.Image` + `pipeline.Scores` image classification with embedded metadata & labels |
| [`examples/detect-objects`](./examples/detect-objects/README.md) | Letterboxed `pipeline.SSD` object detection with NMS, `BoundingBoxProperties`, and auto-unletterboxing |
| [`examples/video-annotate`](./examples/video-annotate/README.md) | Filters `stdin` `rgb24` frames with `pipeline.New(runner, ...)` SSD detection + Go box overlays to `stdout` `rgba` |
| [`examples/classify-audio`](./examples/classify-audio/README.md) | Decodes WAV audio and runs `pipeline.Audio(..., pipeline.AutoMel())` + `pipeline.Scores(...)` |
| [`examples/embed-images`](./examples/embed-images/README.md) | Extracts L2-normalized image embeddings with MediaPipe MobileNetV3-Small (`pipeline.Image` + `pipeline.Embedding`) and ranks similar images |
| [`examples/embed-search`](./examples/embed-search/README.md) | Loads model bytes with `OpenBytes`, binds `Runner` to `pipeline.Vector` + `pipeline.Embedding`, and ranks candidates |

### Lower-Level Runtime, Zero-Copy & Multi-Tensor Examples

| Command | Description |
| :--- | :--- |
| [`examples/quickstart`](./examples/quickstart/README.md) | Stages the LiteRT runtime with `libfetch.Fetch`, opens `testdata/simple_l2_norm.tflite`, and runs one-shot `Engine.Run` (`outputs.FirstSlice[float32]()`) |
| [`examples/libfetch`](./examples/libfetch/README.md) | Downloads verified LiteRT shared libraries from GCS releases or a custom HTTP(S) URL |
| [`examples/modelfetch`](./examples/modelfetch/README.md) | Downloads and caches `.tflite` models from Hugging Face (`owner/repo/model.tflite`) or direct HTTP(S) URLs |
| [`examples/inspect`](./examples/inspect/README.md) | Prints runtime ABI version, registered accelerators, signatures, tensor specs, quantization, `TFLITE_METADATA` (`ContentProperties`), and associated files |
| [`examples/embed`](./examples/embed/README.md) | Runs two one-shot `Engine.Run` embedding inferences and computes cosine similarity |
| [`examples/video-frames`](./examples/video-frames/README.md) | Streams raw RGB frames via `Runner`, `buf.ViewWrite` (`Preprocess*Into`), and `ReadSliceInto` |
| [`examples/bert-qa`](./examples/bert-qa/README.md) | Multi-tensor (`input_ids`, `input_mask`, `segment_ids`) sliding-window QA over files or HTTP URLs with MobileBERT QA |
| [`examples/zerocopy`](./examples/zerocopy/README.md) | Allocates 64-byte aligned host memory via `AllocHostBuffer` and binds directly to `litert.NewRunner` |
| [`examples/low-level`](./examples/low-level/README.md) | Drives `Environment`, `Model`, `CompiledModel`, dynamic resizing, `ViewRead`/`ViewWrite`, and `RunAsync` |
| [`examples/benchmark`](./examples/benchmark/README.md) | Measures warm-up + p50/mean/p95 inference latency and delegation metrics |
| [`examples/serve-http`](./examples/serve-http/README.md) | Concurrent stdlib `net/http` inference server with `RunnerPool`, timeouts, warmup, `/healthz`, and graceful shutdown |
| [`examples/custom-op`](./examples/custom-op/README.md) | Registers a Go-backed `CustomOpKernel` (`MyCustomOp` v1) across `Engine.Run` and concurrent `RunnerPool` execution |
| [`examples/model-chain`](./examples/model-chain/README.md) | Chains two compiled models over a shared `Environment` with `RunAsync`, HW buffer inspection, `Event` checks, `CloneTo`, and `CopyBuffer` |
| [`examples/observability`](./examples/observability/README.md) | Demonstrates `Accelerators()`, `DelegationMetrics()`, structured metrics, per-event & standalone `Profiler`, and dispatch annotations |

## Verification & Benchmarks

Run formatting, static analysis, unit tests with `-race`, and `golangci-lint` locally:

```sh
make all
```

Download LiteRT `2.5.0` shared libraries into a local directory and execute the live runtime integration tests and zero-allocation runner benchmarks:

```sh
go run ./examples/libfetch -dir .cache/litert-2.5.0 -version 2.5.0
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -race ./...
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -tags litertprofile -race ./...
LITERT_LIB="$PWD/.cache/litert-2.5.0" go test -run='^$' -bench=. -benchmem ./pkg/litert/... ./pkg/pipeline/...
```

## Documentation

* [Getting Started](https://vladimirvivien.github.io/litert-go/getting-started/) — Module installation, runtime and model provisioning (`libfetch` / `modelfetch`), and model inspection
* [Tutorials](https://vladimirvivien.github.io/litert-go/tutorials/) — End-to-end walkthroughs for vision, video frames, audio DSP, and embeddings
* [Pipeline Guide](https://vladimirvivien.github.io/litert-go/pipeline/) — Metadata-driven `pkg/pipeline` abstractions, custom escape hatches, and concurrency
* [Engine & Runner](https://vladimirvivien.github.io/litert-go/engine-and-runner/) — `Engine.Run`, zero-allocation `Runner`, zero-copy host buffers, and cancellation
* [Vision, Audio & Tensor](https://vladimirvivien.github.io/litert-go/vision-audio-tensor/) — Stdlib image/video adapters, WAV/log-mel extraction, quantization, and NMS
* [Accelerators & Performance](https://vladimirvivien.github.io/litert-go/accelerators-and-performance/) — CPU XNNPACK, GPU delegates, program caches, delegation metrics, and benchmarks
* [Low-Level API](https://vladimirvivien.github.io/litert-go/low-level/) — `Environment`, `Model`, `CompiledModel`, `TensorBuffer`, async events, custom op kernels, external HW buffers, chaining, and LIFO lifetimes
* [Examples Gallery](https://vladimirvivien.github.io/litert-go/examples/) — All 20 CLI programs and 6 committed `.tflite` test fixtures
* [Production Cookbook](https://vladimirvivien.github.io/litert-go/production-cookbook/) — Concurrent serving, pool sizing, offline container packaging, cache warming, leak checks, and benchmarking
* [Troubleshooting](https://vladimirvivien.github.io/litert-go/troubleshooting/) — Runtime loading, 64-byte alignment, dynamic shapes, and GPU delegate fixes

## License

Licensed under the [Apache License 2.0](./LICENSE).
