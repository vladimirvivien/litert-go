# Examples Gallery

`litert-go` includes **14 runnable CLI programs** under [`examples/`](https://github.com/vladimirvivien/litert-go/blob/main/examples/README.md) plus **5 compact `.tflite` test fixtures** under `testdata/` so you can run quickstarts, inspect tensors, test embeddings, verify zero-copy buffers, drive low-level APIs, and benchmark LiteRT execution immediately after cloning. Each program ships with a dedicated `README.md` covering prerequisites, flags, and example output.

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

## Runnable Against Included `testdata/` Fixtures

Run these 7 programs directly from the repository root with zero external downloads beyond `libLiteRt`:

| Example | API Surface Demonstrated | Command |
|---|---|---|
| [`quickstart`](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/main.go)) | `litert.Open`, `WithAutoFetch`, `RuntimeABIVersion`, and `Engine.Run` | `go run ./examples/quickstart` |
| [`inspect`](https://github.com/vladimirvivien/litert-go/blob/main/examples/inspect/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/inspect/main.go)) | Print runtime ABI version, signatures, tensor specs, quantization, `TFLITE_METADATA`, and associated files (`-model`, `-meta`, `-lib`) | `go run ./examples/inspect -model testdata/simple_l2_norm.tflite` |
| [`embed`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)) | Run an embedding model twice and compute `L2Normalize` + `CosineSimilarity` | `go run ./examples/embed -model testdata/simple_l2_norm.tflite` |
| [`embed-search`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go)) | In-memory loading via `OpenBytes`, reusable `Runner`, `L2Normalize`, and `CosineSimilarity` ranking | `go run ./examples/embed-search` |
| [`zerocopy`](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/main.go)) | 64-byte aligned `AllocHostBuffer[float32]` bound directly to `litert.NewRunner` without `unsafe` | `go run ./examples/zerocopy` |
| [`low-level`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go)) | `Init`, `NewEnvironment`, `Compile`, `ResizeInputNonStrict`, `OutputLayouts`, `CreateInputBuffers`/`CreateOutputBuffers`, `ViewRead`/`ViewWrite`, and `RunAsync` | `go run ./examples/low-level` |
| [`benchmark`](https://github.com/vladimirvivien/litert-go/blob/main/examples/benchmark/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/benchmark/main.go)) | Measure warm-up and steady-state latency (`min`/`p50`/`mean`/`p95`/`max`) + `DelegationMetrics` | `go run ./examples/benchmark -model testdata/simple_l2_norm.tflite -warmup 5 -iters 1000` |

---

## Runtime Fetcher & External Model Examples

Use `libfetch` for standalone binary downloads and supply your own `.tflite` classification, detection, video, audio, or text model to the remaining 7 domain programs:

| Example | API Surface Demonstrated | Command |
|---|---|---|
| [`libfetch`](https://github.com/vladimirvivien/litert-go/blob/main/examples/libfetch/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/libfetch/main.go)) | Streaming MD5/SHA-256 download of LiteRT `2.4.1` libraries (`-version`, `-dir`, `-platform`, `-q`) | `go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1` |
| [`classify-image`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go)) | JPEG/PNG decode, `ResizeCenterCrop` preprocessing (`uint8`/`int8`/`float32`), `eng.Run`, and `ClassifyTopK` | `go run ./examples/classify-image -model path/to/mobilenet.tflite -image path/to/photo.jpg -labels path/to/labels.txt -topk 5` |
| [`detect-objects`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go)) | `ResizeLetterbox`, `DecodeDetections`, `tensor.NMS`, and `UnletterboxBox` coordinate mapping | `go run ./examples/detect-objects -model path/to/ssd.tflite -image path/to/scene.jpg -threshold 0.45 -iou 0.50` |
| [`video-frames`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go)) | Continuous synthetic RGB frame ingestion (`vision.FromRGB`) through `eng.NewRunner()` (`-width`, `-height`, `-frames`) | `go run ./examples/video-frames -model path/to/mobilenet.tflite -width 640 -height 480 -frames 30` |
| [`video-annotate`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/main.go)) | `stdin` `rgb24` -> `stdout` `rgba` filter, `ResizeLetterbox`, `Runner`, `DecodeDetections`, `tensor.NMS`, and box overlay | `ffmpeg -i in.mp4 -vf scale=640:360 -f rawvideo -pix_fmt rgb24 - \| go run ./examples/video-annotate -model ssd.tflite` |
| [`classify-audio`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go)) | WAV decoding, `PreparePCM`, `MelExtractor`, CPU inference, and `ClassifyTopK` (`-wav`, `-rate`, `-topk`) | `go run ./examples/classify-audio -model path/to/yamnet.tflite -wav path/to/sound.wav -labels path/to/labels.txt` |
| [`bert-qa`](https://github.com/vladimirvivien/litert-go/blob/main/examples/bert-qa/README.md) ([source](https://github.com/vladimirvivien/litert-go/blob/main/examples/bert-qa/main.go)) | Local/HTTP `-src`, HTML stripping, WordPiece tokenization, sliding-window `Runner`, and span scoring | `go run ./examples/bert-qa -model path/to/mobilebert_qa.tflite -src examples/bert-qa/samples/tech.txt -q "Who is the chief architect?"` |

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
