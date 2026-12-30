---
title: On-Device ML for Go with LiteRT
hide:
  - navigation
  - toc
---

<div class="lrt-hero" markdown>

<div class="lrt-hero-badges">
  <span class="lrt-pill lrt-pill--cyan">Go 1.27+</span>
  <span class="lrt-pill lrt-pill--emerald">LiteRT 2.5.0+</span>
  <span class="lrt-pill lrt-pill--amber">Linux · macOS · Windows · ARM64</span>
  <span class="lrt-pill lrt-pill--violet">CPU · GPU · NPU</span>
</div>

<h1 class="lrt-hero-title">Build Go Programs with <span class="lrt-gradient-text">Local Machine Learning</span></h1>

<p class="lrt-hero-lead">
  Build self-contained, portable Go programs with fast local machine learning inference on desktop and edge platforms. Powered by Google's <a href="https://ai.google.dev/edge/litert">LiteRT</a>, <code>litert-go</code> runs portable <code>.tflite</code> models directly inside your Go applications for image classification, object detection, video analysis, audio tagging, and vector search across CPU, GPU, and NPU.
</p>

<div class="lrt-hero-actions" markdown>

[Get Started](getting-started.md){ .md-button .lrt-btn-primary }
[Follow a Tutorial](tutorials.md){ .md-button .lrt-btn-secondary }
[Browse Examples](examples.md){ .md-button .lrt-btn-tertiary }

</div>

</div>

<div class="lrt-install-strip" markdown>

<span class="lrt-install-label">:material-package-down: Add the Go module to your project</span>

```bash
go get github.com/vladimirvivien/litert-go@latest
```

</div>

<div class="lrt-callout" markdown>

## What is LiteRT?

**[LiteRT](https://ai.google.dev/edge/litert)** ([source on GitHub](https://github.com/google-ai-edge/LiteRT)) is Google's on-device runtime for high-performance ML deployment on edge platforms—continuing the legacy of TensorFlow Lite as part of the [Google AI Edge](https://ai.google.dev/edge) ecosystem. Built around its modern **Compiled Model** architecture, LiteRT delivers automated hardware acceleration across **XNNPACK** on CPU, **ML Drift** on GPU (Metal, WebGPU, OpenCL), and **unified NPU** silicon from major edge chipset vendors.

Models trained in **PyTorch**, **TensorFlow**, **JAX**, or **Keras** convert and quantize into portable `.tflite` files (alongside ready-to-run models from the [Hugging Face LiteRT Community](https://huggingface.co/litert-community)). `litert-go` brings that runtime natively into standard Go programs so you can ship portable, self-contained edge and desktop binaries with high-level inference pipelines and direct runtime control.

</div>

## See It in Action

Write idiomatic Go for local on-device inference. Stage the LiteRT runtime with `libfetch.Fetch` and models with `modelfetch.Fetch` (or pass local paths directly); each pipeline reads tensor shapes, normalization stats, and embedded labels from `.tflite` metadata automatically.

=== "Image Classification"

    ```go
    rawImg, err := os.ReadFile("photo.jpg")
    if err != nil { log.Fatal(err) }
    img, err := vision.DecodeBytes(rawImg)
    if err != nil { log.Fatal(err) }

    libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
    if err != nil { log.Fatal(err) }
    modelPath, err := modelfetch.Fetch(ctx, "owner/repo/mobilenet_v2.tflite")
    if err != nil { log.Fatal(err) }

    eng, err := litert.Open(ctx, modelPath, litert.WithLibDir(libDir))
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    classify, err := pipeline.New(eng,
        pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
        pipeline.Scores(pipeline.TopK(5)),
    )
    if err != nil { log.Fatal(err) }

    preds, err := classify.Run(ctx, img)
    if err != nil { log.Fatal(err) }
    for _, top := range preds {
        fmt.Printf("%s: %.4f\n", top.Label, top.Score)
    }
    ```

    Full CLI program: [`examples/classify-image/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go)

=== "Object Detection"

    ```go
    rawImg, err := os.ReadFile("scene.jpg")
    if err != nil { log.Fatal(err) }
    img, err := vision.DecodeBytes(rawImg)
    if err != nil { log.Fatal(err) }

    libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
    if err != nil { log.Fatal(err) }
    modelPath, err := modelfetch.Fetch(ctx, "litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/efficientdet_lite0_int8.tflite")
    if err != nil { log.Fatal(err) }

    eng, err := litert.Open(ctx, modelPath, litert.WithLibDir(libDir))
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    detect, err := pipeline.New(eng,
        pipeline.Image(pipeline.Resize(vision.ResizeLetterbox)),
        pipeline.SSD(pipeline.Threshold(0.45), pipeline.NMS(0.50)),
    )
    if err != nil { log.Fatal(err) }

    // Boxes are automatically unletterboxed back to source coordinates with NMS and labels applied.
    dets, err := detect.Run(ctx, img)
    if err != nil { log.Fatal(err) }
    for _, d := range dets {
        fmt.Printf("%s (%.2f): %+v\n", d.Label, d.Score, d.Box)
    }
    ```

    Full CLI programs: [`examples/detect-objects/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go) · [`examples/video-annotate/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/main.go)

=== "Audio Tagging"

    ```go
    rawWAV, err := os.ReadFile("sound.wav")
    if err != nil { log.Fatal(err) }
    pcm, err := audio.DecodeWAVBytes(rawWAV)
    if err != nil { log.Fatal(err) }

    libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
    if err != nil { log.Fatal(err) }
    modelPath, err := modelfetch.Fetch(ctx, "owner/repo/yamnet.tflite")
    if err != nil { log.Fatal(err) }

    eng, err := litert.Open(ctx, modelPath, litert.WithLibDir(libDir))
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    tagger, err := pipeline.New(eng,
        pipeline.Audio(pipeline.SampleRate(16000), pipeline.AutoMel()),
        pipeline.Scores(pipeline.TopK(3), pipeline.ScoreSoftmax),
    )
    if err != nil { log.Fatal(err) }

    preds, err := tagger.Run(ctx, pcm)
    if err != nil { log.Fatal(err) }
    for _, top := range preds {
        fmt.Printf("%s: %.3f\n", top.Label, top.Score)
    }
    ```

    Full CLI program: [`examples/classify-audio/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go)

=== "Vector Embeddings"

    ```go
    libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
    if err != nil { log.Fatal(err) }
    modelPath, err := modelfetch.Fetch(ctx, "litert-community/MediaPipe-ImageEmbedder-MobileNet-V3-Small/mobilenet_v3_small.tflite")
    if err != nil { log.Fatal(err) }

    eng, err := litert.Open(ctx, modelPath, litert.WithLibDir(libDir))
    if err != nil { log.Fatal(err) }
    defer func() { _ = eng.Close() }()

    runner, err := eng.NewRunner()
    if err != nil { log.Fatal(err) }
    defer func() { _ = runner.Close() }()

    embed, err := pipeline.New(runner,
        pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
        pipeline.Embedding(pipeline.L2Normalize()),
    )
    if err != nil { log.Fatal(err) }

    rawA, _ := os.ReadFile("photo_a.jpg")
    rawB, _ := os.ReadFile("photo_b.jpg")
    imgA, _ := vision.DecodeBytes(rawA)
    imgB, _ := vision.DecodeBytes(rawB)

    embA, err := embed.Run(ctx, imgA)
    if err != nil { log.Fatal(err) }
    embB, err := embed.Run(ctx, imgB)
    if err != nil { log.Fatal(err) }

    sim, err := tensor.CosineSimilarity(embA, embB)
    if err != nil { log.Fatal(err) }
    fmt.Printf("cosine similarity: %.4f\n", sim)
    ```

    Full CLI programs: [`examples/embed-images/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-images/main.go) · [`examples/embed-search/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go) · [`examples/embed/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed/main.go)

---

## Why litert-go?

Build portable CLI tools, edge services, IoT appliances, and desktop media applications with local ML inference powered by LiteRT `2.5.0+`.

<div class="grid cards" markdown>

-   :material-devices:{ .lg .middle } __Local Inference, Portable Go Binaries__

    ---

    Compile standard Go binaries (`CGO_ENABLED=0`) that run local ML models across Linux (`x86_64` and `ARM64`), macOS Apple Silicon, and Windows (`x86_64` and `ARM64`)—with checksum-verified runtime and model staging (`pkg/libfetch`, `pkg/modelfetch`) or offline pre-staged deployment for edge devices and containers.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-pipe:{ .lg .middle } __Train Anywhere, Run in Go__

    ---

    Execute portable `.tflite` models converted from PyTorch, TensorFlow, JAX, or Keras through concise, metadata-driven pipelines. Tensor dimensions, normalization stats, confidence thresholds, box layouts, and embedded labels configure automatically.

    [:octicons-arrow-right-24: Pipeline guide](pipeline.md)

-   :material-chip:{ .lg .middle } __Edge-Ready CPU, GPU & NPU Acceleration__

    ---

    Tap into LiteRT's Compiled Model runtime for multi-threaded XNNPACK CPU execution, GPU acceleration on Metal, WebGPU, and OpenCL with cached shader programs, and unified NPU dispatch with delegation metrics.

    [:octicons-arrow-right-24: Accelerators & Performance](accelerators-and-performance.md)

-   :material-image-filter-center-focus:{ .lg .middle } __Pure-Go Vision, Audio & Math Helpers__

    ---

    Decode JPEG/PNG images, raw RGB/YUV video frames, and WAV recordings, compute STFT log-mel spectrograms, crop detections, and rank vector similarity using built-in helpers powered entirely by the Go standard library.

    [:octicons-arrow-right-24: Vision, Audio & Tensor](vision-audio-tensor.md)

-   :material-speedometer:{ .lg .middle } __Built for Real-Time Edge Throughput__

    ---

    Sustain low-latency video, camera, and audio streams with reusable inference sessions, concurrent worker pools sharing compiled model weights, and 64-byte aligned zero-copy host memory.

    [:octicons-arrow-right-24: Engine & Runner](engine-and-runner.md)

-   :material-tune-variant:{ .lg .middle } __Direct Low-Level Runtime Control__

    ---

    Drop down directly to environments, compiled models, dynamic shape resizing, Go-backed custom operator kernels, structured metrics and profiling, caller-managed async events, external hardware buffers, and multi-model chaining.

    [:octicons-arrow-right-24: Low-level API](low-level.md)

</div>

---

## How It Fits Together

Compile with standard `go build` (`CGO_ENABLED=0`) for effortless cross-platform portability. At runtime, your Go binary loads Google's official LiteRT Compiled Model library directly in-process so local models execute right alongside your Go application logic on desktop and edge hardware.

```mermaid
flowchart LR
    App["Portable Go Application"] --> Pipe["High-Level Pipelines & Media Helpers"]
    App --> Direct["Direct Runtime Control"]
    Pipe --> Bind["In-Process LiteRT Binding"]
    Direct --> Bind
    Bind --> Lib["Google LiteRT Compiled Model Runtime"]
    Lib --> Model["Portable .tflite Model (PyTorch · TF · JAX · Keras)"]
    Lib --> HW["Edge & Desktop Hardware (CPU · GPU · NPU)"]
```

---

## Start Building

Choose the path that matches where you want to start.

<div class="grid cards" markdown>

-   :material-lightning-bolt:{ .lg .middle } __Install & Run Your First Model__

    ---

    Add `litert-go` to a Go `1.27+` project, stage the LiteRT runtime and `.tflite` models with `libfetch` and `modelfetch`, and run your first model in minutes.

    [:octicons-arrow-right-24: Getting started](getting-started.md)

-   :material-pipe:{ .lg .middle } __Learn the Pipeline API__

    ---

    Compose image, audio, vector, and custom model heads cleanly with metadata-driven defaults, concurrent pools, and two-stage detection workflows.

    [:octicons-arrow-right-24: Pipeline guide](pipeline.md)

-   :material-compass-outline:{ .lg .middle } __Follow Step-by-Step Tutorials__

    ---

    Walk through four complete projects: image classification, object detection and video streams, audio spectrogram tagging, and vector similarity search.

    [:octicons-arrow-right-24: Open tutorials](tutorials.md)

-   :material-code-braces:{ .lg .middle } __Explore Runnable Examples__

    ---

    Browse 20 ready-to-run CLI programs spanning high-level pipelines, concurrent HTTP serving, custom operator kernels, multi-model chaining, runtime observability, image similarity, video tagging, extractive QA, runtime/model staging, zero-copy memory, low-level runtime control, and benchmarking.

    [:octicons-arrow-right-24: Examples gallery](examples.md)

</div>

---

> Minimum runtime: **LiteRT 2.5.0+** ([LiteRT docs](https://ai.google.dev/edge/litert) · [GitHub](https://github.com/google-ai-edge/LiteRT)) · Licensed under **Apache-2.0** · Looking to run generative `.litertlm` LLMs in Go? See [litertlm-go](https://github.com/vladimirvivien/litertlm-go).
