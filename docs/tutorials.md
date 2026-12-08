# Tutorials

Follow these step-by-step walkthroughs to build real AI workflows inside Go binaries. Each tutorial covers one complete end-to-end pattern—image classification, object detection and video frame loops, audio spectrogram tagging, and local vector embeddings—using copy-ready Go code.

!!! tip "Before You Begin"

    Every tutorial requires **Go `1.27` or newer**. Enable `litert.WithAutoFetch()` in your `litert.Open` call to download and verify LiteRT `2.4.1` shared libraries automatically on first run. Most domain workflows bind via `pkg/pipeline` on top of `*litert.Engine` or `*litert.Runner`—see the [Pipeline Guide](pipeline.md) for details.

<div class="grid cards" markdown>

-   :material-image-search:{ .lg .middle } __1. Classify Images with LiteRT and Go__

    ---

    Decode PNG/JPEG images and run a `pipeline.Image` + `pipeline.Scores` classification pipeline with automatic dtype dispatch, metadata normalization, and Top-K label lookup.

    **Models:** MobileNetV2 / EfficientNet-Lite · **Time:** ~5 min

    [:octicons-arrow-right-24: Start Tutorial 1](tutorial-image-classification.md)

-   :material-vector-square:{ .lg .middle } __2. Detect Objects & Stream Video Frames__

    ---

    Letterbox images and decode SSD boxes with `pipeline.SSD` (NMS, `BoundingBoxProperties`, and auto-unletterboxing), and stream continuous RGB/YUV frames through `Runner`.

    **Models:** SSD MobileNet / EfficientDet · **Time:** ~10 min

    [:octicons-arrow-right-24: Start Tutorial 2](tutorial-object-detection.md)

-   :material-waveform:{ .lg .middle } __3. Process Audio & Extract Log-Mel Spectrograms__

    ---

    Decode RIFF/WAVE files, downmix and resample PCM to 16 kHz mono, configure STFT log-mel spectrograms, and classify audio events via `pipeline.Audio`.

    **Models:** YAMNet / Whisper frontends · **Time:** ~8 min

    [:octicons-arrow-right-24: Start Tutorial 3](tutorial-audio-dsp.md)

-   :material-vector-polyline:{ .lg .middle } __4. Generate Embeddings & Similarity Search__

    ---

    Embed a `.tflite` file inside a Go binary with `//go:embed`, bind a reusable `Runner` to `pipeline.Vector` + `pipeline.Embedding`, and score matches with cosine similarity.

    **Models:** MobileNet Embedder / Custom `.tflite` · **Time:** ~8 min

    [:octicons-arrow-right-24: Start Tutorial 4](tutorial-embeddings.md)

</div>

Want focused single-command CLI tools instead of guided walkthroughs? Visit the [Examples Gallery](examples.md) to browse the runnable programs under `examples/`.
