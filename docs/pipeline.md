# High-Level Pipelines (`pkg/pipeline`)

`pkg/pipeline` pairs declarative functional options with a standard imperative `Run(ctx, input)` API so Go applications can execute local computer vision, audio, and embedding `.tflite` models directly—automatically resolving tensor layouts, preprocessing, quantization, and embedded labels from model metadata.

---

## Architecture & Lifecycle

Call `pipeline.New(exec, inSpec, outSpec, opts...)` once during startup to validate tensor shapes and element types against `exec`, resolve embedded `"TFLITE_METADATA"`, load labels, and precompute extractors (such as STFT mel filterbanks). Call `p.Run(ctx, input)` inside request handlers or media loops:

```go
classify, err := pipeline.New(eng,
	pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
	pipeline.Scores(pipeline.TopK(5)),
)
if err != nil {
	return err
}

preds, err := classify.Run(ctx, img)
if err != nil {
	return err
}
for _, p := range preds {
	fmt.Printf("[%d] %s (%.4f)\n", p.Index, p.Label, p.Score)
}
```

`Pipeline` borrows `exec` and owns no separate native handles, so it does not expose `Close()`. Close the underlying `*litert.Engine`, `*litert.Runner`, or `*litert.RunnerPool` when finished.

---

## Choosing an `Executor`

Any `litert` executor implementing `ParsedMetadata() (*litert.ModelMetadata, error)` works directly in `pipeline.New`:

| Executor | Execution Semantics | Concurrency & Allocation Profile |
|---|---|---|
| `*litert.Engine` | Allocates a transient runner per `Run` call (`eng.Do`) | Safe for one-off or CLI workloads without managing runner lifetimes |
| `*litert.Runner` | Executes directly on pre-allocated `TensorBuffer` handles | Best for sequential media loops (`video-annotate`, `embed-search`); single-goroutine only |
| `*litert.RunnerPool` | Leases a dedicated pool slot via `pool.Do` per `Run` call | Safe for concurrent goroutines under `-race`; per-run letterbox state stays stack-local |

Select non-default model signatures with `pipeline.WithSignature(key)` or `pipeline.WithSignatureIndex(index)`. For dynamic-shape models on `*litert.Engine` or `*litert.RunnerPool`, set concrete static dimensions via `pipeline.WithInputShape(name, dims...)` or `pipeline.WithInputShapes(map[string]tensor.Shape{...})`. Dynamic-batch `Image` tensors (`[-1, H, W, C]`) and single-dynamic-axis `Audio`, `AudioSamples`, and `Vector[T]` inputs (such as `[-1]`, `[1, -1]`, or `[-1, 64]`) resize automatically per run on `*Engine` and `*RunnerPool`.

For concurrent HTTP or gRPC request handlers, pass a `*litert.RunnerPool` directly into `pipeline.New` so each concurrent `Run` call safely leases an isolated interpreter slot without extra synchronization:

```go
pool, err := eng.NewRunnerPool(4)
if err != nil {
	return err
}
defer func() { _ = pool.Close() }()

classify, err := pipeline.New(pool,
	pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
	pipeline.Scores(pipeline.TopK(5)),
)
if err != nil {
	return err
}
// Safe to call classify.Run(ctx, img) concurrently across request goroutines.
```

---

## Built-In Input & Output Specs

### Input Specs

| Spec | Input Type | Options |
|---|---|---|
| `pipeline.Image(opts...)` | `image.Image` | `Resize`, `PadColor`, `Interpolation`, `ChannelOrder`, `MeanStd`, `Grayscale`, `Scaler`, `TensorName`, `TensorIndex` |
| `pipeline.Audio(opts...)` | `audio.PCM` | `SampleRate`, `MelConfig`, `AutoMel`, `TensorName`, `TensorIndex` |
| `pipeline.AudioSamples(opts...)` | `[]float32` | `SampleRate`, `MelConfig`, `AutoMel`, `TensorName`, `TensorIndex` |
| `pipeline.Vector[T](opts...)` | `[]T` (`litert.Element`) | `TensorName`, `TensorIndex` |
| `pipeline.Input(fn)` | Custom `In` | Direct access to `*pipeline.InputBuffers` (`Buffer`, `BufferByName`, `NumBuffers`, `SetLetterbox`) |

### Output Specs

| Spec | Output Type | Options |
|---|---|---|
| `pipeline.Scores(opts...)` | `[]vision.Classification` | `TopK`, `MinScore`, `ScoreAuto` / `ScoreSoftmax` / `ScoreRaw`, `Labels`, `LabelsFile`, `TensorName`, `TensorIndex` |
| `pipeline.SSD(opts...)` | `[]pipeline.Detection` | `Threshold`, `NMS`, `ClassAgnosticNMS`, `NoNMS`, `OutputIndices`, `Labels`, `LabelsFile` |
| `pipeline.Embedding(opts...)` | `[]float32` | `L2Normalize`, `TensorName`, `TensorIndex` |
| `pipeline.Output(fn)` | Custom `Out` | Direct access to `*pipeline.Result` and `res.Letterbox()` |

---

## Metadata Auto-Configuration Precedence

When `"TFLITE_METADATA"` is present inside a `.tflite` model, `pipeline.New` automatically configures preprocessing and postprocessing defaults while keeping explicit caller options strictly higher priority:

> **Explicit Functional Option > `"TFLITE_METADATA"` (`M001`) > Library Default**

Specifically:

* **Image normalization (`ElementFloat32`):** Uses explicit `MeanStd(...)` if provided, otherwise reads `meta.InputNormalization(idx)` (`NormalizationStats`), and falls back to `{Mean: [0,0,0], Std: [255,255,255]}` (`[0, 1]` scaling). Quantized `uint8`/`int8` inputs use byte values directly and reject explicit `MeanStd(...)`.
* **Single-channel / grayscale images:** 1-channel image tensors (`[..., 1]`) automatically enable Rec.601 luminance conversion without needing `Grayscale()`.
* **Audio sample rate:** Uses explicit `SampleRate(hz)`, otherwise explicit `MelConfig.SampleRate`, then `AudioProperties.SampleRate` from metadata, then the active mel config sample rate. `AutoMel()` enables YAMNet (`64` bins) or Whisper (`80` bins) mel extraction when the input tensor ends in dimension `64` or `80`.
* **Labels (`Scores` & `SSD`):** Checks non-empty `LabelsFile(path)`, then explicit `Labels(slice)`, then embedded `TENSOR_AXIS_LABELS` / `TENSOR_VALUE_LABELS` associated files (`meta.OutputLabels` / `meta.Labels`). Passing `LabelsFile("")` falls back automatically to embedded metadata labels.
* **Confidence thresholds:** `MinScore(...)` on `Scores` and `Threshold(...)` on `SSD` override `ScoreThresholding.GlobalThreshold` from metadata (`SSD` defaults to `0.5` when neither is present).
* **Bounding box layouts (`SSD`):** Supports both 2-output MediaPipe anchor-based SSD models (decoding raw anchor deltas via embedded `DETECTOR_METADATA` anchors and `TensorsDecodingOptions`, automatically skipping a `"background"` class at index `0`) and 3- or 4-output TFLite SSD models (reading `BoundingBoxProperties` `Index`, `BoundingBoxType`: `BOUNDARIES` / `UPPER_LEFT` / `CENTER`, and `CoordinateType`: `RATIO` / `PIXEL`, and inferring reordered EfficientDet-Lite outputs automatically).
* **Automatic unletterboxing:** Pairing `Image(Resize(vision.ResizeLetterbox))` with `SSD(...)` passes per-run `LetterboxInfo` through a stack-local context so detections return in normalized `[0, 1]` source-image coordinates automatically.

Call `p.Describe()` to inspect the resolved signature, tensor shapes/dtypes, normalization source, and label provenance:

```go
log.Println(detect.Describe())
```

---

## Composing Multi-Stage Workflows Imperatively

Because `Pipeline.Run` is ordinary Go code—without combinator chains or hidden type-growth graphs—multi-model workflows retain full access to the original frame, coordinates, and crops:

```go
dets, err := detect.Run(ctx, frame)
if err != nil {
	return err
}
for _, d := range dets {
	if d.Label != "person" {
		continue
	}
	crop := vision.CropBox(frame, d.Box)
	if crop == nil {
		continue
	}
	preds, err := classifyCrop.Run(ctx, crop)
	if err != nil {
		return err
	}
	fmt.Printf("%s box=%+v -> %+v\n", d.Label, d.Box, preds)
}
```

---

## Custom Escape Hatches (`Input` / `Output`)

When a model uses custom multi-tensor heads or multiple named inputs while still benefiting from built-in preprocessing or postprocessing on the other side, use `pipeline.Input` or `pipeline.Output`:

```go
type boxScores struct {
	boxes  []float32
	scores []float32
	lb     vision.LetterboxInfo
	hasLB  bool
}

custom, err := pipeline.New(eng,
	pipeline.Image(pipeline.Resize(vision.ResizeLetterbox)),
	pipeline.Output(func(res *pipeline.Result) (boxScores, error) {
		boxes, err := res.Buffer(0).ReadSlice[float32]()
		if err != nil {
			return boxScores{}, err
		}
		scores, err := res.Buffer(1).ReadSlice[float32]()
		if err != nil {
			return boxScores{}, err
		}
		lb, hasLB := res.Letterbox()
		return boxScores{boxes: boxes, scores: scores, lb: lb, hasLB: hasLB}, nil
	}),
)
```

---

## Choosing Between `pkg/pipeline` and Lower-Level `pkg/litert`

* **Use `pkg/pipeline`** for standard image classification, SSD object detection, video frame filters, WAV/mel audio classification, dense embeddings, or hybrid custom heads over `*Engine`, `*Runner`, or `*RunnerPool`.
* **Use direct `pkg/litert` (`Engine`, `Runner`, `RunnerPool`, `CompiledModel`)** when orchestrating multi-input state machines or token loops (such as sliding-window WordPiece QA in [`examples/bert-qa`](https://github.com/vladimirvivien/litert-go/blob/main/examples/bert-qa/main.go)), binding caller-allocated `HostBuffer[T]` memory ([`examples/zerocopy`](https://github.com/vladimirvivien/litert-go/blob/main/examples/zerocopy/main.go)), managing explicit async `Event` handles ([`examples/low-level`](https://github.com/vladimirvivien/litert-go/blob/main/examples/low-level/main.go)), or executing dynamic-shape multi-tensor graphs directly via `eng.Run` / `runner.Run`.
