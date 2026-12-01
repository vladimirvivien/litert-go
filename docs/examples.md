# Examples Gallery

`litert-go` includes **8 runnable CLI programs** under `examples/` plus **5 compact `.tflite` test fixtures** under `testdata/` so you can inspect tensors, verify embeddings, and benchmark LiteRT execution immediately after cloning.

---

## How to Run Any Example

Pass `-lib <dir>` or set `LITERT_LIB` to use an existing LiteRT `2.4.1` directory, or omit both flags so the example downloads and verifies shared libraries automatically via `litert.WithAutoFetch()`.

=== "Auto-Fetch (Zero Setup)"

    ```bash
    go run ./examples/inspect -model testdata/simple_l2_norm.tflite
    ```

=== "Explicit Library (Linux / macOS)"

    ```bash
    go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
    LITERT_LIB="$PWD/.cache/litert-2.4.1" go run ./examples/inspect -model testdata/simple_l2_norm.tflite
    ```

=== "Explicit Library (Windows PowerShell)"

    ```powershell
    go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
    $Env:LITERT_LIB = "$PWD\.cache\litert-2.4.1"
    go run ./examples/inspect -model testdata/simple_l2_norm.tflite
    ```

---

## Runnable Example Programs

| Example | API Surface Demonstrated | Command |
|---|---|---|
| [`libfetch`](https://github.com/vladimirvivien/litert-go/tree/main/examples/libfetch) | Streaming MD5/SHA-256 download of LiteRT `2.4.1` libraries (`-version`, `-dir`, `-platform`, `-q`) | `go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1` |
| [`inspect`](https://github.com/vladimirvivien/litert-go/tree/main/examples/inspect) | Print runtime ABI version, signatures, tensor specs, quantization, and optional metadata (`-model`, `-meta`, `-lib`) | `go run ./examples/inspect -model testdata/simple_l2_norm.tflite` |
| [`classify-image`](https://github.com/vladimirvivien/litert-go/tree/main/examples/classify-image) | JPEG/PNG decode, `ResizeCenterCrop` preprocessing (`uint8`/`int8`/`float32`), `eng.Run`, and `ClassifyTopK` | `go run ./examples/classify-image -model path/to/mobilenet.tflite -image path/to/photo.jpg -labels path/to/labels.txt -topk 5` |
| [`detect-objects`](https://github.com/vladimirvivien/litert-go/tree/main/examples/detect-objects) | `ResizeLetterbox`, `DecodeDetections`, `tensor.NMS`, and `UnletterboxBox` coordinate mapping | `go run ./examples/detect-objects -model path/to/ssd.tflite -image path/to/scene.jpg -threshold 0.45 -iou 0.50` |
| [`video-frames`](https://github.com/vladimirvivien/litert-go/tree/main/examples/video-frames) | Continuous synthetic RGB frame ingestion (`vision.FromRGB`) through `eng.NewRunner()` (`-width`, `-height`, `-frames`) | `go run ./examples/video-frames -model path/to/mobilenet.tflite -width 640 -height 480 -frames 30` |
| [`classify-audio`](https://github.com/vladimirvivien/litert-go/tree/main/examples/classify-audio) | WAV decoding, `PreparePCM`, `MelSpectrogram`, and `ClassifyTopK` (`-wav`, `-rate`, `-topk`) | `go run ./examples/classify-audio -model path/to/yamnet.tflite -wav path/to/sound.wav -labels path/to/labels.txt` |
| [`embed`](https://github.com/vladimirvivien/litert-go/tree/main/examples/embed) | Run an embedding model twice and compute `L2Normalize` + `CosineSimilarity` | `go run ./examples/embed -model testdata/simple_l2_norm.tflite` |
| [`benchmark`](https://github.com/vladimirvivien/litert-go/tree/main/examples/benchmark) | Measure warm-up and steady-state latency (`min`/`p50`/`mean`/`p95`/`max`) + `DelegationMetrics` (`-warmup`, `-iters`, `-threads`, `-gpu`) | `go run ./examples/benchmark -model testdata/simple_l2_norm.tflite -warmup 5 -iters 50` |

---

## Included `.tflite` Test Fixtures

Five compact `<2 KB` models live under [`testdata/`](https://github.com/vladimirvivien/litert-go/tree/main/testdata) for immediate testing with `inspect`, `embed`, and `benchmark`:

| Fixture | Purpose |
|---|---|
| `simple_l2_norm.tflite` | Static `[1, 768]` float32 L2 normalization model |
| `reverse_signature_model.tflite` | Multi-input (`x`, `y`) and multi-output (`sum`, `prod`) signature dispatch |
| `simple_add_dynamic_shape.tflite` | Dynamic-shape addition model for `WithInputShapes` and `ResizeInputNonStrict` |
| `simple_quantized_ops.tflite` | Quantized `int16` arithmetic |
| `mul_quant.tflite` | Quantized multiplication graph |
