---
title: On-Device AI for Go with LiteRT
hide:
  - navigation
  - toc
---

<div class="lrt-hero" markdown>

<div class="lrt-hero-badges">
  <span class="lrt-pill lrt-pill--cyan">Go 1.26.2+</span>
  <span class="lrt-pill lrt-pill--emerald">LiteRT 2.4.1+</span>
  <span class="lrt-pill lrt-pill--amber">Linux · macOS · Windows</span>
  <span class="lrt-pill lrt-pill--violet">Zero CGO</span>
</div>

<h1 class="lrt-hero-title">Build Local AI Apps <span class="lrt-gradient-text">Right Inside Go</span></h1>

<p class="lrt-hero-lead">
  <code>litert-go</code> binds Google's LiteRT <code>CompiledModel</code> C API directly into Go binaries without CGO—powering image classification, object detection, video frame pipelines, audio tagging, vector embeddings, and custom <code>.tflite</code> graphs in-process.
</p>

<div class="lrt-hero-actions" markdown>

[Get Started](getting-started.md){ .md-button .lrt-btn-primary }
[Follow a Tutorial](tutorials.md){ .md-button .lrt-btn-secondary }
[Browse 12 Examples](examples.md){ .md-button }

</div>

</div>

<div class="lrt-install-strip" markdown>

<span class="lrt-install-label">:material-package-down: Add the Go module to your project</span>

```bash
go get github.com/vladimirvivien/litert-go@latest
```

</div>

## See It in Action

Choose a workflow below. Each snippet runs inside your Go binary and downloads the verified LiteRT shared runtime automatically when `litert.WithAutoFetch()` is enabled.

=== "Image Classification"

    ```go
    rawImg, err := os.ReadFile("photo.jpg")
    if err != nil { log.Fatal(err) }
    img, err := vision.DecodeBytes(rawImg)
    if err != nil { log.Fatal(err) }

    eng, err := litert.Open(ctx, "mobilenet_v2.tflite",
        litert.WithAutoFetch(),
        litert.WithAccelerator(litert.AccelCPU),
        litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
    )
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    sig := eng.DefaultSignature()
    inSpec, outSpec := sig.Inputs()[0], sig.Outputs()[0]
    pixels, _, err := vision.PreprocessUint8(img, vision.Config{
        Width: int(inSpec.Type.Shape[2]), Height: int(inSpec.Type.Shape[1]),
        ResizeMode: vision.ResizeCenterCrop,
    })
    if err != nil { log.Fatal(err) }

    outputs, err := eng.Run(ctx, litert.NamedInputs{inSpec.Name: pixels})
    if err != nil { log.Fatal(err) }

    probs, err := tensor.DequantizeUint8(outputs[outSpec.Name].([]uint8), tensor.QuantParams{
        Scale: outSpec.Quantization.Scale, ZeroPoint: outSpec.Quantization.ZeroPoint,
    })
    if err != nil { log.Fatal(err) }

    for _, top := range vision.ClassifyTopK(probs, labels, 5) {
        fmt.Printf("%s: %.4f\n", top.Label, top.Score)
    }
    ```

    Full CLI program: [`examples/classify-image/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go)

=== "Zero-Alloc Video Loop"

    ```go
    runner, err := eng.NewRunner()
    if err != nil { log.Fatal(err) }
    defer func() { _ = runner.Close() }()

    inSpec := eng.DefaultSignature().Inputs()[0]
    cfg := vision.Config{
        Width:  int(inSpec.Type.Shape[2]),
        Height: int(inSpec.Type.Shape[1]),
    }
    out := make([]float32, outCount)

    for _, rawRGB := range cameraFrames {
        frame, err := vision.FromRGB(rawRGB, 640, 480, 0)
        if err != nil { log.Fatal(err) }
        tensorIn, _, err := vision.PreprocessFloat32(frame, cfg)
        if err != nil { log.Fatal(err) }

        if err := litert.WriteSlice(runner.Input(0), tensorIn); err != nil { log.Fatal(err) }
        if err := runner.Run(ctx); err != nil { log.Fatal(err) }
        if err := litert.ReadSliceInto(runner.Output(0), out); err != nil { log.Fatal(err) }

        bestClass := tensor.Argmax(out)
        fmt.Println("class:", bestClass)
    }
    ```

    Full CLI program: [`examples/video-frames/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go)

=== "Audio Spectrogram"

    ```go
    rawWAV, err := os.ReadFile("sound.wav")
    if err != nil { log.Fatal(err) }
    pcm, err := audio.DecodeWAVBytes(rawWAV)
    if err != nil { log.Fatal(err) }
    mono := audio.PreparePCM(pcm, 16000)

    ext, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
    if err != nil { log.Fatal(err) }
    melFeatures, _ := ext.Extract(mono)

    eng, err := litert.Open(ctx, "audio_spectrogram.tflite",
        litert.WithAutoFetch(),
        litert.WithAccelerator(litert.AccelCPU),
    )
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    sig := eng.DefaultSignature()
    outputs, err := eng.Run(ctx, litert.NamedInputs{
        sig.Inputs()[0].Name: melFeatures,
    })
    if err != nil { log.Fatal(err) }

    scores := tensor.Softmax(outputs[sig.Outputs()[0].Name].([]float32))
    for _, top := range vision.ClassifyTopK(scores, labels, 3) {
        fmt.Printf("%s: %.3f\n", top.Label, top.Score)
    }
    ```

    Full CLI program: [`examples/classify-audio/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go)

=== "Vector Embeddings"

    ```go
    //go:embed models/embedder.tflite
    var modelBytes []byte

    eng, err := litert.OpenBytes(ctx, modelBytes, litert.WithAutoFetch())
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    sig := eng.DefaultSignature()
    inName, outName := sig.Inputs()[0].Name, sig.Outputs()[0].Name

    outA, err := eng.Run(ctx, litert.NamedInputs{inName: vecA})
    if err != nil { log.Fatal(err) }
    outB, err := eng.Run(ctx, litert.NamedInputs{inName: vecB})
    if err != nil { log.Fatal(err) }

    embA := tensor.L2Normalize(outA[outName].([]float32))
    embB := tensor.L2Normalize(outB[outName].([]float32))
    sim, err := tensor.CosineSimilarity(embA, embB)
    if err != nil { log.Fatal(err) }

    fmt.Printf("cosine similarity: %.4f\n", sim)
    ```

    Full CLI programs: [`examples/embed-search/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go) · [`examples/embed/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)

---

## What You Can Build

Ship standalone Go CLIs, edge microservices, and desktop media tools powered by LiteRT `2.4.1+`.

<div class="grid cards" markdown>

-   :material-package-down:{ .lg .middle } __Automatic Runtime Provisioning__

    ---

    Download official LiteRT `2.4.1` shared libraries and Windows DirectX Shader Compiler DLLs on demand with MD5 and SHA-256 verification via `pkg/libfetch`.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-speedometer:{ .lg .middle } __Zero-Alloc Inference Runner__

    ---

    Pre-pin tensor argument slots once with `Engine.NewRunner()` so repeated `runner.Run(ctx)` calls execute with zero steady-state heap allocations.

    [:octicons-arrow-right-24: Engine & Runner](engine-and-runner.md)

-   :material-memory:{ .lg .middle } __64-Byte Aligned Zero-Copy Host Buffers__

    ---

    Allocate aligned host slices with `litert.AllocAlignedBytes` and bind them directly via `litert.NewHostBuffer` without intermediate tensor copies.

    [:octicons-arrow-right-24: Zero-copy buffers](engine-and-runner.md#zero-copy-host-buffers)

-   :material-image-filter-center-focus:{ .lg .middle } __Computer Vision & Video Frames__

    ---

    Decode PNG/JPEG streams, ingest raw RGB, RGBA, and YCbCr420 video planes, apply center-crop or letterbox resizing, and map detections back with `UnletterboxBox`.

    [:octicons-arrow-right-24: Vision, Audio & Tensor](vision-audio-tensor.md#vision-preprocessing-and-postprocessing)

-   :material-waveform:{ .lg .middle } __Audio DSP & Log-Mel Spectrograms__

    ---

    Parse RIFF/WAVE audio (8/16/24/32-bit PCM and float32), downmix to mono, resample linearly, and compute STFT log-mel spectrograms using only the Go standard library.

    [:octicons-arrow-right-24: Audio DSP tutorial](tutorial-audio-dsp.md)

-   :material-matrix:{ .lg .middle } __Quantized Ops, NMS & Vector Math__

    ---

    Quantize and dequantize `uint8`/`int8` tensors, run `Softmax`, `Argmax`, and `TopK`, filter bounding boxes with `IoU` and `NMS`, and score vectors with `L2Normalize` and `CosineSimilarity`.

    [:octicons-arrow-right-24: Tensor utilities](vision-audio-tensor.md#tensor-math-and-quantization)

-   :material-chip:{ .lg .middle } __CPU, GPU & NPU Acceleration__

    ---

    Configure XNNPACK CPU thread pools and weight caches, WebGPU/Metal/OpenCL GPU delegates with program serialization, and inspect node delegation metrics.

    [:octicons-arrow-right-24: Accelerators & Performance](accelerators-and-performance.md)

-   :material-tune-variant:{ .lg .middle } __Full Low-Level Runtime Control__

    ---

    Drive `Environment`, `Model`, `Options`, `CompiledModel`, `TensorBuffer`, `Event`, and `Profiler` handles directly for dynamic shape resizing and async execution.

    [:octicons-arrow-right-24: Low-level API](low-level.md)

</div>

---

## How It Fits Together

Your Go binary loads the official `libLiteRt` shared library in-process via `purego` and `jupiterrider/ffi`—requiring no C compiler toolchain at build time and no sidecar model server at runtime.

```mermaid
flowchart LR
    App["Your Go Application"] --> HL["High-Level API: Engine · Runner · Typed Slices"]
    App --> Helpers["Domain Helpers: pkg/vision · pkg/audio · pkg/tensor"]
    App --> LL["Low-Level API: Environment · Model · CompiledModel · TensorBuffer"]
    HL --> Bind["In-Process FFI: purego + jupiterrider/ffi"]
    LL --> Bind
    Bind --> Lib["Official LiteRT Shared Library: libLiteRt (2.4.1+)"]
    Lib --> HW["Accelerators: CPU (XNNPACK) · GPU (WebGPU / Metal / OpenCL) · NPU"]
    Lib --> Model["Local .tflite Model"]
```

---

## Start Building

Choose the path that matches your goal.

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } __Install & Run First Inference__

    ---

    Add `litert-go` to a Go `1.26.2+` module, fetch `libLiteRt` automatically, and inspect a `.tflite` model.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-compass-outline:{ .lg .middle } __Follow End-to-End Tutorials__

    ---

    Build four complete projects: image classification, object detection and video streams, audio spectrogram tagging, and vector embeddings.

    [:octicons-arrow-right-24: Open tutorials](tutorials.md)

-   :material-code-braces:{ .lg .middle } __Run Repository Examples__

    ---

    Run all 12 CLI tools in `examples/` covering quickstart, fetching, inspection, classification, detection, video, audio, embeddings, zero-copy, low-level APIs, and benchmarking.

    [:octicons-arrow-right-24: Examples gallery](examples.md)

-   :material-gauge:{ .lg .middle } __Tune Accelerators & Latency__

    ---

    Configure CPU threads, GPU shader caches, delegation metrics, and steady-state benchmarks.

    [:octicons-arrow-right-24: Accelerators guide](accelerators-and-performance.md)

</div>

---

> Minimum runtime: **LiteRT 2.4.1+** · Licensed under **Apache-2.0** · Generative `.litertlm` LLM orchestration lives in [litertlm-go](https://github.com/vladimirvivien/litertlm-go).
