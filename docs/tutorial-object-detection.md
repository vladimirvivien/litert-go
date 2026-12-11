# Detect Objects & Tag Video Streams

Build single-image object detectors and real-time tagged video pipelines in Go with the `pkg/pipeline` API. Bind `pipeline.Image` and `pipeline.SSD` onto `*litert.Engine`, `*litert.Runner`, or `*litert.RunnerPool` so letterbox resizing, metadata normalization, non-maximum suppression (NMS), coordinate restoration, and embedded label resolution run automatically.

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~10 min</span>
  <span class="lrt-pill lrt-pill--emerald">Object Detection &amp; Tagged Video</span>
  <span class="lrt-pill lrt-pill--amber">pkg/pipeline + SSD</span>
  <span class="lrt-pill lrt-pill--violet">Runner &amp; RunnerPool</span>
</div>

---

## Part 1 — Single-Image Object Detection (`pkg/pipeline` on `Engine`)

Single-image detection binds `pipeline.Image` and `pipeline.SSD` onto `*litert.Engine`. The complete CLI lives in [`examples/detect-objects/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go).

### Step 1 — Decode an Image and Open the Engine

Decode PNG or JPEG bytes with `vision.DecodeBytes`, stage the LiteRT runtime with `libfetch.Fetch(ctx, libfetch.LatestVersion)` when `-lib` and `LITERT_LIB` are unset, and open your local `.tflite` model with `litert.Open` (stage remote models beforehand via `modelfetch.Fetch` or `examples/modelfetch`):

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"image/color"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "detect-objects: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "", "path to object detection .tflite model")
	imagePath := flag.String("image", "", "path to PNG or JPEG image")
	labelsPath := flag.String("labels", "", "optional path to newline-separated label file")
	threshold := flag.Float64("threshold", 0.45, "minimum detection score")
	iouThresh := flag.Float64("iou", 0.50, "NMS IoU threshold")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *imagePath == "" {
		return fmt.Errorf("usage: detect-objects -model ssd.tflite -image photo.jpg [-labels labels.txt]")
	}

	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
	}

	ctx := context.Background()
	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
	}

	eng, err := litert.Open(ctx, *modelPath,
		litert.WithLibDir(dir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()
```

### Step 2 — Bind a Letterboxed SSD Pipeline

Pair `pipeline.Image` with `vision.ResizeLetterbox` to preserve the source aspect ratio, and attach `pipeline.SSD` to decode bounding boxes, scores, and labels:

```go
	detect, err := pipeline.New(eng,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(float32(*threshold)),
			pipeline.NMS(float32(*iouThresh)),
			pipeline.LabelsFile(*labelsPath),
		),
	)
	if err != nil {
		return err
	}
```

At startup, `pipeline.New` inspects the compiled signature and embedded `"TFLITE_METADATA"` to wire five stages automatically:

* **Input sizing and dtype dispatch:** Reads `[1, H, W, C]` (`uint8`, `int8`, or `float32`) and writes letterboxed pixels directly into mapped native input memory via `vision.Preprocess*Into` and `ViewWrite`.
* **2-, 3-, or 4-output SSD detection:** Handles 2-output MediaPipe anchor-based detectors (decoding raw anchor deltas via embedded `DETECTOR_METADATA` anchors, such as Hugging Face `litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0` and `MediaPipe-ObjectDetector-SSD-MobileNet-V2`) as well as 3- or 4-output TFLite SSD and reordered EfficientDet-Lite signatures. Override non-standard layouts explicitly with `pipeline.OutputIndices(boxes, classes, scores, count)` (pass `-1` for `classes` and `count` on 2-output models).
* **Box coordinate decoding:** Applies embedded `BoundingBoxProperties` (`BOUNDARIES`, `UPPER_LEFT`, or `CENTER`; `RATIO` or `PIXEL`) and unletterboxes surviving boxes back to normalized `[0, 1]` source-image coordinates via `vision.UnletterboxBox`.
* **Score filtering and NMS:** Applies `pipeline.Threshold` (falling back to metadata `ScoreThresholding`, then `0.5`) and per-class `tensor.NMS` (switch with `pipeline.ClassAgnosticNMS(iou)` or `pipeline.NoNMS()`).
* **Label resolution:** Uses `-labels` when non-empty, otherwise extracts embedded `TENSOR_VALUE_LABELS` or `TENSOR_AXIS_LABELS` from the `.tflite` ZIP trailer. Call `detect.Describe()` to log the resolved shapes, normalization source, threshold source, and label provenance.

### Step 3 — Run Inference and Print Detections

Call `detect.Run(ctx, img)` to obtain sorted `[]pipeline.Detection` entries carrying normalized `[YMin, XMin, YMax, XMax]` boxes, `ClassID`, `Score`, and resolved `Label`:

```go
	dets, err := detect.Run(ctx, img)
	if err != nil {
		return err
	}
	for _, d := range dets {
		fmt.Printf("%-20s score=%.3f box=[%.3f, %.3f, %.3f, %.3f]\n",
			d.Label, d.Score, d.Box.YMin, d.Box.XMin, d.Box.YMax, d.Box.XMax)
	}
	return nil
}
```

Run [`examples/detect-objects`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go) against any TFLite SSD model:

```bash
go run ./examples/detect-objects -model path/to/ssd_mobilenet.tflite -image path/to/scene.jpg -threshold 0.45 -iou 0.50
```

*(Sample output; labels, scores, and boxes depend on your model and image.)*

```text
dog                  score=0.912 box=[0.214, 0.138, 0.879, 0.542]
bicycle              score=0.784 box=[0.302, 0.411, 0.845, 0.918]
```

### Two-Stage Detect-Then-Classify (`vision.CropBox`)

Because `pipeline.Run` is ordinary Go code, you can crop each detected region directly from the source image and pass it into a second classifier pipeline:

```go
dets, err := detect.Run(ctx, img)
if err != nil {
	return err
}
for _, d := range dets {
	crop := vision.CropBox(img, d.Box)
	if crop == nil {
		continue
	}
	preds, err := classifyCrop.Run(ctx, crop)
	if err != nil {
		return err
	}
	if len(preds) > 0 {
		fmt.Printf("%s (%.2f) -> %s (%.2f)\n", d.Label, d.Score, preds[0].Label, preds[0].Score)
	}
}
```

---

## Part 2 — Tag Video Streams with `pkg/pipeline` over `Runner`

Passing `*litert.Engine` into `pipeline.New` allocates temporary `TensorBuffer` handles on each `Run` call. For continuous video streams from `ffmpeg`, a decoder, or a camera, pre-allocate buffers once with `eng.NewRunner()` and pass that `*litert.Runner` to `pipeline.New`. The declarative `Image` and `SSD` options stay identical while every frame reuses the same native input and output buffers.

```mermaid
flowchart LR
    Dec["ffmpeg decode (rgb24)"] --> Buf["Reusable RGBA Frame"]
    Buf --> Pipe["pipeline.New(runner, Image, SSD)"]
    Pipe --> Draw["Draw Boxes and Labels"]
    Draw --> Enc["ffmpeg encode (MP4 / GIF)"]
```

The complete runnable video tagging filter lives in [`examples/video-annotate`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/main.go) (see its [step-by-step walkthrough](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/README.md)).

### Raw Frame Adapters vs Reusable Frame Buffers

`pkg/vision` provides standard-library adapters for converting raw camera or decoder planes into `image.Image`:

| Function | Input Format | Return Type |
|---|---|---|
| `vision.FromRGB(data, w, h, stride)` | Packed 24-bit RGB | `*image.RGBA` |
| `vision.FromRGBA(data, w, h, stride)` | Packed 32-bit RGBA | `*image.RGBA` |
| `vision.FromYCbCr420(y, cb, cr, w, h, yStride, cStride)` | Planar YUV 4:2:0 | `*image.YCbCr` |

Use these adapters whenever a camera SDK hands you standalone RGB, RGBA, or YUV 4:2:0 buffers. In a tight `stdin`/`stdout` filter loop like `examples/video-annotate`, allocate one `rawRGB` byte slice (`width * height * 3`) and one `*image.RGBA` canvas (`width x height`) outside the loop and overwrite them in place on every frame.

### Step 1 — Allocate a `Runner` and Bind the Detection Pipeline

Compile the model with CPU threads (or `litert.AccelGPU | litert.AccelCPU` for GPU delegation with CPU fallback), create a reusable `Runner`, and bind `pipeline.New` onto `runner`:

```go
libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
if err != nil {
	return err
}

eng, err := litert.Open(ctx, modelPath,
	litert.WithLibDir(libDir),
	litert.WithAccelerator(litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithLogSeverity(litert.LogWarning),
)
if err != nil {
	return err
}
defer func() { _ = eng.Close() }()

runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

detect, err := pipeline.New(runner,
	pipeline.Image(
		pipeline.Resize(vision.ResizeLetterbox),
		pipeline.Interpolation(vision.InterpBilinear),
		pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
	),
	pipeline.SSD(
		pipeline.Threshold(0.45),
		pipeline.NMS(0.50),
		pipeline.LabelsFile(labelsPath),
	),
)
if err != nil {
	return err
}
```

### Step 2 — Stream Frames, Tag Detections, and Emit Raw `rgba`

Read fixed-size `rgb24` frames from `in`, copy pixels into the reused `*image.RGBA`, call `detect.Run(ctx, img)`, paint bounding boxes and labels directly into `img.Pix`, and stream the raw `rgba` bytes to `out`:

```go
rawRGB := make([]byte, width*height*3)
img := image.NewRGBA(image.Rect(0, 0, width, height))

for {
	if _, err := io.ReadFull(in, rawRGB); err != nil {
		if errors.Is(err, io.EOF) {
			break
		}
		return fmt.Errorf("read frame: %w", err)
	}

	copyRGB24ToRGBA(img, rawRGB, width, height)

	dets, err := detect.Run(ctx, img)
	if err != nil {
		return fmt.Errorf("detect frame: %w", err)
	}
	for _, d := range dets {
		// Paint d.Box, d.Label, and d.Score onto img (see examples/video-annotate/draw.go).
		drawDetection(img, d.Box, d.Label, d.Score, classColor(d.ClassID))
	}

	if _, err := out.Write(img.Pix); err != nil {
		return fmt.Errorf("write frame: %w", err)
	}
}
```

Because `stdout` carries raw `W x H x 4` pixel bytes, write all logs and FPS summaries to `os.Stderr`. Returning an error on any non-`io.EOF` read failure (including `io.ErrUnexpectedEOF`) ensures truncated frames fail visibly instead of producing desynchronized video output.

### Step 3 — Run the End-to-End `ffmpeg` Tagging Pipeline

Download a sample clip and Google's metadata-embedded `EfficientDet-Lite0` model into a temporary directory outside the repository:

```bash
mkdir -p /tmp/litert-video
curl -fsSL -o /tmp/litert-video/vehicles.mp4 \
  https://media.roboflow.com/supervision/video-examples/vehicles.mp4
curl -fsSL -o /tmp/litert-video/efficientdet_lite0.tflite \
  https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/object_detection/android/lite-model_efficientdet_lite0_detection_metadata_1.tflite
```

Pipe decoded `rgb24` frames through `examples/video-annotate` and encode the tagged `rgba` stream back into MP4 or GIF:

=== "Annotated MP4"

    ```bash
    ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
      go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 | \
      ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 25 -i - \
        -c:v libx264 -pix_fmt yuv420p -movflags +faststart /tmp/litert-video/annotated.mp4
    ```

=== "Looping GIF (12 FPS)"

    ```bash
    ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "fps=12,scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
      go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 | \
      ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 12 -i - \
        -vf "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer" \
        -loop 0 /tmp/litert-video/preview.gif
    ```

=== "GPU Acceleration"

    ```bash
    ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
      go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 -gpu | \
      ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 25 -i - \
        -c:v libx264 -pix_fmt yuv420p -movflags +faststart /tmp/litert-video/annotated.mp4
    ```

*(Sample `stderr` output; frame rates and detection counts differ by host, model, and clip.)*

```text
Annotated 125 frames (640x360, 184 detections) in 3.233s (38.7 FPS)
```

!!! note "Keep frame dimensions and frame rate aligned across pipes"

    Match `scale=W:H`, `-width W -height H`, and `-s WxH` across all three commands, and set the encoder `-r` rate to your source clip's FPS (`vehicles.mp4` is 25 FPS). On Windows, PowerShell 5.1 alters binary data across `|` pipes; run piped video commands in Linux, macOS, WSL, Git Bash, `cmd.exe`, or PowerShell 7.4+.

### Scaling to Concurrent Video Streams (`RunnerPool`)

A single `*litert.Runner` must execute on one goroutine at a time. When tagging multiple camera feeds or parallel frame batches concurrently, swap `eng.NewRunner()` for `eng.NewRunnerPool(size)` and keep the rest of the pipeline unchanged:

```go
pool, err := eng.NewRunnerPool(4,
	litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2})),
)
if err != nil {
	return err
}
defer func() { _ = pool.Close() }()

detect, err := pipeline.New(pool,
	pipeline.Image(
		pipeline.Resize(vision.ResizeLetterbox),
		pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
	),
	pipeline.SSD(pipeline.Threshold(0.45), pipeline.NMS(0.50)),
)
if err != nil {
	return err
}
// Safe to call detect.Run(ctx, frame) concurrently across camera goroutines.
```

Pool slots share the parent `Engine`'s model weights in memory while keeping per-slot native interpreters and per-run letterbox geometry isolated under `-race`. Keep `poolSize * NumThreads <= runtime.GOMAXPROCS(0)` to prevent CPU thread oversubscription.

---

## Part 3 — Direct `Runner` Buffer Control (`examples/video-frames`)

When only your output head is custom (for example, anchor-free boxes or keypoints), stay on `pkg/pipeline` and attach a custom [`pipeline.Output`](pipeline.md#custom-escape-hatches-input-output) callback alongside `pipeline.Image`. Drop down to direct `*litert.Runner` buffer calls when driving custom multi-tensor graphs or benchmarking raw frame throughput.

`examples/video-frames` writes resized pixels directly into mapped native input memory using `runner.Input(0).ViewWrite` paired with `vision.Preprocess*Into`, eliminating intermediate pixel slice allocations:

```go
runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

sig := eng.DefaultSignature()
inSpec, outSpec := sig.Inputs()[0], sig.Outputs()[0]
cfg := vision.Config{
	Width:         int(inSpec.Type.Shape[2]),
	Height:        int(inSpec.Type.Shape[1]),
	Interpolation: vision.InterpBilinear,
}

rgba := image.NewRGBA(image.Rect(0, 0, srcWidth, srcHeight))
outElems, _ := outSpec.Type.NumElements()
outFloat := make([]float32, outElems)

for _, rawRGB := range frameStream {
	copyRGBToRGBA(rgba, rawRGB, srcWidth, srcHeight)

	// Map native input buffer memory and write preprocessed pixels in place.
	err := runner.Input(0).ViewWrite(func(dst []float32) error {
		_, pErr := vision.PreprocessFloat32Into(dst, rgba, cfg)
		return pErr
	})
	if err != nil {
		return err
	}
	if err := runner.Run(ctx); err != nil {
		return err
	}
	if err := runner.Output(0).ReadSliceInto(outFloat); err != nil {
		return err
	}
}
```

For `uint8` and `int8` vision models, switch the `ViewWrite` callback slice type to `[]uint8` (`vision.PreprocessUint8Into`) or `[]int8` (`vision.PreprocessInt8Into`), as shown in [`examples/video-frames/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go).

`runner.Run(context.Background())` pins its FFI argument slots at construction and executes with zero heap allocations per call. To eliminate host-to-runtime copies completely with 64-byte aligned Go slices, see [Zero-Copy Host Buffers](engine-and-runner.md#zero-copy-host-buffers).

Run [`examples/video-frames`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/README.md) to measure synthetic RGB frame throughput on any 4D NHWC vision model:

```bash
go run ./examples/video-frames -model path/to/mobilenet_v2.tflite -width 640 -height 480 -frames 120
```

*(Sample output; host-specific frame rates differ by CPU and model.)*

```text
Processed 120 frames in 1.482s (81.0 FPS)
```

---

## Next Steps

* Process WAV recordings and log-mel spectrograms in [Process Audio & Extract Log-Mel Spectrograms](tutorial-audio-dsp.md).
* Learn custom `pipeline.Input` / `pipeline.Output` callbacks and metadata precedence in the [Pipeline Guide](pipeline.md).
* Explore `RunnerPool`, dynamic input shapes (`litert.WithInputShapes`), and zero-copy `AllocHostBuffer` in [Engine & Runner](engine-and-runner.md).
* Configure GPU program caches and measure accelerator delegation in [Accelerators & Performance](accelerators-and-performance.md).
