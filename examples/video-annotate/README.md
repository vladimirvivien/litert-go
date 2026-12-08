# Video Object Detection and Annotation Walkthrough

Build a streaming Go video filter ([main.go](./main.go) and [draw.go](./draw.go)) that reads raw `rgb24` frames from `stdin`, binds a `pkg/pipeline` SSD object detector onto a pre-allocated `litert.Runner`, draws bounding boxes and bitmap labels in Go, and writes annotated `rgba` frames to `stdout`.

```text
+-------------+   rgb24 (stdin)    +-------------------------+   rgba (stdout)   +---------------+
| ffmpeg      | -----------------> | video-annotate          | ----------------> | ffmpeg        |
| decode/clip |  W x H x 3 bytes   | Runner + pkg/pipeline   |  W x H x 4 bytes  | encode MP4/GIF|
+-------------+                    +-------------------------+                   +---------------+
```

Each stage handles one focused job in the pipeline:

- **`litert-go` (`pkg/litert`, `pkg/pipeline`, `pkg/vision`):** Resolves and loads `libLiteRt` via `litert.WithAutoFetch()`, pre-allocates a reusable `litert.Runner`, and binds `pipeline.Image` + `pipeline.SSD` onto `runner` to handle letterbox resizing, SSD decoding, NMS, unletterboxing, and embedded label resolution.
- **Go standard library (`image`, `image/color`, `io`):** Converts packed `rgb24` bytes into `*image.RGBA`, paints bounding-box outlines and contrast-adjusted 5x7 bitmap labels onto the frame buffer, and streams raw `rgba` bytes without external graphics or font packages.
- **`ffmpeg`:** Demuxes source video containers, rescales and resamples frames into `rgb24`, and encodes annotated `rgba` frames back into H.264 `.mp4` or palette-tuned `.gif` files—keeping video codec complexity outside Go so you can feed any clip, webcam stream, or output container with shell flags alone.

Because `stdout` carries raw pixel bytes (`W x H x 4` bytes per frame), all status and summary lines write exclusively to `stderr`.

## About the model

This walkthrough uses Google's **EfficientDet-Lite0** object detection model (`lite-model_efficientdet_lite0_detection_metadata_1.tflite`, Apache License 2.0), trained on the 80-class COCO dataset (`car`, `truck`, `bus`, `person`, `bicycle`, traffic signs, and everyday objects).

Inspecting the model reports one `uint8` image input tensor, four `float32` detection output tensors, and embedded `TFLITE_METADATA` carrying class labels:

- **Input `serving_default_images:0` (`u8[1, 320, 320, 3]`):** Expects 320x320 RGB pixels in NHWC layout (`quant=(scale=0.0078125, zp=127)`).
- **Output `StatefulPartitionedCall:3` (`location`):** Normalized `[YMin, XMin, YMax, XMax]` bounding-box coordinates in `[0, 1]`.
- **Output `StatefulPartitionedCall:2` (`category`):** Zero-based float-encoded class indices matching `labelmap.txt`.
- **Output `StatefulPartitionedCall:1` (`score`):** Confidence scores in `[0, 1]` for each candidate box.
- **Output `StatefulPartitionedCall:0` (`number of detections`):** Valid detection count emitted for the current frame.
- **Embedded `labelmap.txt` (`TENSOR_VALUE_LABELS`, 661 bytes):** Packed in `"TFLITE_METADATA"` and the trailing `.tflite` ZIP archive so label lookup works without a separate text file.

`pipeline.New(runner, pipeline.Image(...), pipeline.SSD(...))` handles four requirements cleanly at initialization time:

1. **Automatic input sizing and dtype selection:** `pipeline.Image` reads `[1, 320, 320, 3]` (`u8`) and streams letterboxed pixels directly into the mapped runner buffer (`vision.PreprocessUint8Into` + `ViewWrite`).
2. **Buffer-backed SSD output decoding:** `pipeline.SSD` reads compiled output sizes directly from `runner` buffers via `ViewRead`, runs `tensor.NMS`, and applies `BoundingBoxProperties` from `TFLITE_METADATA`.
3. **Embedded label loading:** When `-labels` is empty, `pipeline.LabelsFile(cfg.labels)` falls back to `labelmap.txt` extracted from `"TFLITE_METADATA"`.
4. **Automatic unletterboxing:** Pairing `pipeline.Image(pipeline.Resize(vision.ResizeLetterbox), ...)` with `pipeline.SSD(...)` unletterboxes every surviving detection back into `[0, 1]` `640x360` coordinates before [draw.go](./draw.go) paints overlays.

Any 3- or 4-output TFLite SSD model (such as metadata-embedded SSD MobileNetV1 or EfficientDet-Lite) runs through the same code path.

## Run the example

You need Go `1.27` or newer and `ffmpeg` on `PATH` (for example `sudo apt install ffmpeg` on Ubuntu/WSL or `brew install ffmpeg` on macOS). Run the commands below from the repository root (if your working directory is `examples/video-annotate/`, replace `go run ./examples/video-annotate` with `go run .`).

Download the sample traffic video and `EfficientDet-Lite0` model into a temporary directory outside the repository:

```sh
mkdir -p /tmp/litert-video
curl -fsSL -o /tmp/litert-video/vehicles.mp4 \
  https://media.roboflow.com/supervision/video-examples/vehicles.mp4
curl -fsSL -o /tmp/litert-video/efficientdet_lite0.tflite \
  https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/object_detection/android/lite-model_efficientdet_lite0_detection_metadata_1.tflite
```

Verify the model's input dimensions, output tensors, and embedded `TFLITE_METADATA` labels with [inspect](../inspect/README.md):

```sh
go run ./examples/inspect -model /tmp/litert-video/efficientdet_lite0.tflite
```

Annotate the first 5 seconds of `vehicles.mp4` into an H.264 `.mp4` clip (passing `-hide_banner -loglevel error` to both `ffmpeg` stages keeps `stderr` readable so Go status messages and errors remain visible):

```sh
ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
  go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 | \
  ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 30 -i - \
    -c:v libx264 -pix_fmt yuv420p -movflags +faststart /tmp/litert-video/annotated.mp4
```

Generate a compact 5-second looping GIF at 12 FPS by adding `fps=12` on decode and `palettegen`/`paletteuse` on encode:

```sh
ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "fps=12,scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
  go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 | \
  ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 12 -i - \
    -vf "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer" \
    -loop 0 /tmp/litert-video/preview.gif
```

Pass `-gpu` to offload supported graph ops to your GPU delegate while keeping CPU fallback enabled:

```sh
ffmpeg -hide_banner -loglevel error -i /tmp/litert-video/vehicles.mp4 -t 5 -vf "scale=640:360" -f rawvideo -pix_fmt rgb24 - | \
  go run ./examples/video-annotate -model /tmp/litert-video/efficientdet_lite0.tflite -width 640 -height 360 -gpu | \
  ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s 640x360 -r 30 -i - \
    -c:v libx264 -pix_fmt yuv420p -movflags +faststart /tmp/litert-video/annotated.mp4
```

Keep dimensions identical across all three pipeline stages (`scale=W:H`, `-width W -height H`, and `-s WxH`). On Windows, PowerShell 5.1 alters binary stdout across `|` pipes; run the pipeline from Linux, macOS, WSL, Git Bash, `cmd.exe`, or PowerShell 7.4+.

### CLI flags

Pass flags after `go run ./examples/video-annotate` to adjust frame dimensions, detection thresholds, labels, acceleration, or runtime paths:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a 4-output TFLite SSD object detection `.tflite` model. |
| `-width` | `640` | Input and output raw frame width in pixels. |
| `-height` | `360` | Input and output raw frame height in pixels. |
| `-labels` | `""` | Optional newline-separated class label file; falls back to embedded model labels when present. |
| `-threshold` | `0.45` | Minimum detection confidence score. |
| `-iou` | `0.50` | Intersection-over-Union threshold for `tensor.NMS`. |
| `-threads` | `4` | CPU XNNPACK thread count. |
| `-gpu` | `false` | Enable `litert.AccelGPU` alongside `litert.AccelCPU` fallback. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

## Code walkthrough

[main.go](./main.go) separates model/pipeline setup (`openEngine`, `eng.NewRunner()`, `pipeline.New`) from the per-frame stream loop (`annotateStream`), while [draw.go](./draw.go) handles color selection, bounding boxes, and 5x7 bitmap label rendering.

### Step 1 — Open the model and bind a `Runner` to `pkg/pipeline`

`openEngine` compiles the model with `litert.AccelCPU` (plus `AccelGPU` when `-gpu` is passed), allocates a reusable `litert.Runner` via `eng.NewRunner()`, and binds `pipeline.New` onto `runner`:

```go
runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

detectPipe, err := pipeline.New(runner,
	pipeline.Image(
		pipeline.Resize(vision.ResizeLetterbox),
		pipeline.Interpolation(vision.InterpBilinear),
		pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
	),
	pipeline.SSD(
		pipeline.Threshold(float32(cfg.threshold)),
		pipeline.NMS(float32(cfg.iouThresh)),
		pipeline.LabelsFile(cfg.labels),
	),
)
```

### Step 2 — Stream raw frames and draw overlays

`annotateStream` reuses a single `width * height * 3` RGB buffer across frames, runs `detect(img)` on each decoded `*image.RGBA`, and calls `drawDetection` directly with each returned `pipeline.Detection` (`d.Box`, `d.Label`, `d.Score`):

```go
		dets, detErr := detect(img)
		if detErr != nil {
			return frames, totalDets, fmt.Errorf("detect frame %d: %w", frames, detErr)
		}
		for _, d := range dets {
			drawDetection(img, d.Box, d.Label, d.Score, classColor(d.ClassID))
		}
		totalDets += len(dets)

		if _, writeErr := out.Write(img.Pix); writeErr != nil {
			return frames, totalDets, fmt.Errorf("write frame %d: %w", frames, writeErr)
		}
		frames++
```

Overlay helpers in [draw.go](./draw.go) paint boxes and tags directly into `img.Pix`:

- `classColor` selects a deterministic color per class index from a 12-color palette (`detectionPalette`).
- `drawDetection` draws a 2 px outline (or 3 px when width is `>= 720`), places a filled tag pill above the top-left corner (tucking inside the box when near the top edge), and selects black or white text from background luminance (`0.299*R + 0.587*G + 0.114*B > 160`).
- `drawText` renders `"<label> <score>"` using the built-in 5x7 ASCII bitmap table (`font5x7`) scaled at `1x` (`< 480px`) or `2x` (`>= 480px`).

When `ffmpeg` finishes decoding and closes `stdin`, `io.ReadFull` returns `io.EOF` (or `io.ErrUnexpectedEOF` on an incomplete trailing buffer) and `annotateStream` exits cleanly while printing summary stats to `stderr`.

## Verification and related examples

Run the unit tests covering stream filtering and box rendering with race detection enabled:

```sh
go test -race -v ./examples/video-annotate/...
```

For related vision and lower-level performance patterns, see:

- [detect-objects](../detect-objects/README.md) — single-image SSD object detection with `pkg/pipeline`
- [video-frames](../video-frames/README.md) — lower-level `Runner.Input(0).WriteSlice` / `ReadSliceInto` frame loop
- [inspect](../inspect/README.md) — tensor shapes, quantization parameters, and embedded `.tflite` metadata inspection
- [zerocopy](../zerocopy/README.md) — eliminating input and output slice copies via 64-byte aligned `AllocHostBuffer`
