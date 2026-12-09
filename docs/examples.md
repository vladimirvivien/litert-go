# Examples Gallery

`litert-go` includes **14 runnable CLI programs** under [`examples/`](https://github.com/vladimirvivien/litert-go/blob/main/examples/README.md) plus **5 compact `.tflite` test fixtures** under `testdata/` covering high-level `pkg/pipeline` workflows, direct `Engine` / `Runner` execution, zero-copy host buffers, low-level runtime control, and benchmarking. Each program ships with a dedicated `README.md` covering prerequisites, flags, and example output.

---

## How to Run Any Example

Pass `-lib <dir>` or set `LITERT_LIB` to use an existing LiteRT `2.4.1` directory, or omit both flags so the example downloads and verifies shared libraries automatically via `litert.WithAutoFetch()`.

=== "Auto-Fetch (Zero Setup)"

    ```bash
    go run ./examples/quickstart
    ```

=== "Explicit Library (Linux / macOS)"

    ```bash
    go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
    LITERT_LIB="$PWD/.cache/litert-2.4.1" go run ./examples/quickstart
    ```

=== "Explicit Library (Windows PowerShell)"

    ```powershell
    go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
    $Env:LITERT_LIB = "$PWD\.cache\litert-2.4.1"
    go run ./examples/quickstart
    ```

---

## High-Level Pipeline Examples (`pkg/pipeline`)

These domain programs configure preprocessing, metadata lookup, and postprocessing declaratively via `pipeline.New` over `*litert.Engine` or `*litert.Runner` (`embed-search` runs immediately against `testdata/simple_l2_norm.tflite`):

| Example | What It Demonstrates | Command |
|---|---|---|
| [`classify-image`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go)) | Classifies JPEG/PNG images with automatic metadata normalization, dtype handling, and Top-K labels | `go run ./examples/classify-image -model path/to/mobilenet.tflite -image path/to/photo.jpg -labels path/to/labels.txt -topk 5` |
| [`detect-objects`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go)) | Detects objects in letterboxed images with NMS, coordinate restoration, and embedded label resolution | `go run ./examples/detect-objects -model path/to/ssd.tflite -image path/to/scene.jpg -threshold 0.45 -iou 0.50` |
| [`video-annotate`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/main.go)) | Reads `rgb24` frames from `ffmpeg`, runs SSD detection on a reusable runner, and paints boxes onto `rgba` output | `ffmpeg -i in.mp4 -vf scale=640:360 -f rawvideo -pix_fmt rgb24 - \| go run ./examples/video-annotate -model ssd.tflite` |
| [`classify-audio`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go)) | Decodes WAV files, resamples PCM to mono, extracts log-mel spectrograms when needed, and prints Top-K audio tags | `go run ./examples/classify-audio -model path/to/yamnet.tflite -wav path/to/sound.wav -labels path/to/labels.txt` |
| [`embed-search`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go)) | Loads model bytes from memory, computes L2-normalized embeddings cleanly, and ranks matches by cosine similarity | `go run ./examples/embed-search` |

---

## Lower-Level Runtime, Zero-Copy & Multi-Tensor Examples (`pkg/litert`)

Use these programs when you want direct control over `Engine`, `Runner`, `HostBuffer[T]`, low-level `CompiledModel`/`Environment`, embedded metadata inspection, or custom multi-tensor loops (`bert-qa`):

| Example | What It Demonstrates | Command |
|---|---|---|
| [`quickstart`](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/main.go)) | Minimal one-shot `.tflite` execution with automatic runtime fetching and ABI version check | `go run ./examples/quickstart` |
| [`inspect`](https://github.com/vladimirvivien/litert-go/blob/main/examples/inspect/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/inspect/main.go)) | Inspects model signatures, tensor shapes, quantization params, embedded `TFLITE_METADATA`, and ZIP assets | `go run ./examples/inspect -model testdata/simple_l2_norm.tflite` |
| [`embed`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)) | Executes two one-shot embeddings and computes their normalized cosine similarity directly | `go run ./examples/embed -model testdata/simple_l2_norm.tflite` |
| [`video-frames`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go)) | Streams synthetic raw RGB camera frames across pre-allocated inference buffers without pipelines | `go run ./examples/video-frames -model path/to/mobilenet.tflite -width 640 -height 480 -frames 30` |
| [`bert-qa`](https://github.com/vladimirvivien/litert-go/blob/main/examples/bert-qa/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/bert-qa/main.go)) | WordPiece tokenizes local files or URLs and extracts answers via sliding-window MobileBERT QA inference | `go run ./examples/bert-qa -model path/to/mobilebert_qa.tflite -src examples/bert-qa/samples/tech.txt -q "Who is the chief architect?"` |
| [`zerocopy`](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/main.go)) | Binds 64-byte aligned Go memory directly to `LiteRT` for zero-copy I/O without `unsafe` | `go run ./examples/zerocopy` |
| [`low-level`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go)) | Drives `Environment`, `Model`, `CompiledModel`, dynamic shape resizing, mapped buffer views, and async execution directly | `go run ./examples/low-level` |
| [`benchmark`](https://github.com/vladimirvivien/litert-go/blob/main/examples/benchmark/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/benchmark/main.go)) | Benchmarks warm-up and percentile latency (`min`/`p50`/`mean`/`p95`/`max`) plus accelerator delegation metrics | `go run ./examples/benchmark -model testdata/simple_l2_norm.tflite -warmup 5 -iters 1000` |
| [`libfetch`](https://github.com/vladimirvivien/litert-go/blob/main/examples/libfetch/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/libfetch/main.go)) | Prefetches and verifies official LiteRT `2.4.1` shared libraries for offline or CI use | `go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1` |

---

## Included `.tflite` Test Fixtures

Five compact `<2 KB` models live under [`testdata/`](https://github.com/vladimirvivien/litert-go/tree/main/testdata) for immediate testing:

| Fixture | Purpose |
|---|---|
| `simple_l2_norm.tflite` | Static `[1, 768]` float32 L2 normalization model |
| `reverse_signature_model.tflite` | Multi-input (`x`, `y`) and multi-output (`sum`, `prod`) signature dispatch |
| `simple_add_dynamic_shape.tflite` | Dynamic-shape addition model for `WithInputShapes` and `ResizeInputNonStrict` |
| `simple_quantized_ops.tflite` | Quantized `int16` arithmetic |
| `mul_quant.tflite` | Quantized multiplication graph |
