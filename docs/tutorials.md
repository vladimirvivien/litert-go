# Tutorials

Follow these step-by-step walkthroughs to build real AI workflows inside Go binaries. Each tutorial covers one complete end-to-end pattern—image classification, object detection and video frame loops, audio spectrogram tagging, and local vector embeddings—using copy-ready Go code.

!!! tip "Before You Begin"

    Every tutorial requires **Go `1.27` or newer**. Enable `litert.WithAutoFetch()` in your `litert.Open` call to download and verify LiteRT `2.4.1` shared libraries automatically on first run. Most domain workflows bind via `pkg/pipeline` on top of `*litert.Engine` or `*litert.Runner`—see the [Pipeline Guide](pipeline.md) for details.

<div class="grid cards" markdown>

-   :material-image-search:{ .lg .middle } __1. Classify Images with LiteRT and Go__

    ---

    Decode PNG or JPEG images and classify them with automatic dtype handling, metadata normalization, and Top-K label lookup.

    **Models:** MobileNetV2 / EfficientNet-Lite · **Time:** ~5 min

    [:octicons-arrow-right-24: Start Tutorial 1](tutorial-image-classification.md)

-   :material-vector-square:{ .lg .middle } __2. Detect Objects & Stream Video Frames__

    ---

    Preserve aspect ratio with letterboxing, filter detections with non-maximum suppression, map boxes back to source images, and stream live video frames.

    **Models:** SSD MobileNet / EfficientDet · **Time:** ~10 min

    [:octicons-arrow-right-24: Start Tutorial 2](tutorial-object-detection.md)

-   :material-waveform:{ .lg .middle } __3. Process Audio & Extract Log-Mel Spectrograms__

    ---

    Decode WAV recordings, normalize audio to 16 kHz mono PCM, extract log-mel spectrograms automatically, and tag sound events.

    **Models:** YAMNet / Whisper frontends · **Time:** ~8 min

    [:octicons-arrow-right-24: Start Tutorial 3](tutorial-audio-dsp.md)

-   :material-vector-polyline:{ .lg .middle } __4. Generate Embeddings & Similarity Search__

    ---

    Embed a `.tflite` model inside a Go binary, run a reusable inference session for unit-normalized vectors, and rank matches with cosine similarity.

    **Models:** MobileNet Embedder / Custom `.tflite` · **Time:** ~8 min

    [:octicons-arrow-right-24: Start Tutorial 4](tutorial-embeddings.md)

</div>

Want focused single-command CLI tools instead of guided walkthroughs? Visit the [Examples Gallery](examples.md) to browse the runnable programs under `examples/`.
