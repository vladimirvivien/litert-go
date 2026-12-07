# Video Object Detection and Annotation Walkthrough

Build a streaming Go video filter ([main.go](./main.go) and [draw.go](./draw.go)) that reads raw `rgb24` frames from `stdin`, detects objects on every frame with LiteRT `2.4.1`, draws bounding boxes and bitmap labels in Go, and writes annotated `rgba` frames to `stdout`.

```text
+-------------+   rgb24 (stdin)    +----------------+   rgba (stdout)   +---------------+
| ffmpeg      | -----------------> | video-annotate | ----------------> | ffmpeg        |
| decode/clip |  W x H x 3 bytes   | LiteRT Runner  |  W x H x 4 bytes  | encode MP4/GIF|
+-------------+                    +----------------+                   +---------------+
```

Each stage handles one focused job in the pipeline:

- **`litert-go` (`pkg/litert`, `pkg/vision`, `pkg/tensor`):** Resolves and loads the `libLiteRt` shared library automatically via `litert.WithAutoFetch()`, maintains a pre-allocated `litert.Runner` across frames, scales and letterboxes raw RGB buffers, decodes SSD outputs, filters scores, and applies non-maximum suppression (`tensor.NMS`).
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

In [main.go](./main.go), four parts of the code interact directly with this layout:

1. **Automatic input sizing and dtype selection:** `run` inspects `sig.Inputs()[0]` (`[1, 320, 320, 3]`, `u8`), sets `vision.ResizeLetterbox` target width and height to `320x320`, and dispatches `vision.PreprocessUint8` inside `writePreprocessed`.
2. **Buffer-backed output allocation:** TFLite SSD post-processing subgraphs (`StatefulPartitionedCall` / `TFLite_Detection_PostProcess`) declare empty `shape=[]` tensors in model signature metadata while allocating fixed-capacity buffers at compilation time. `allocOutputBuffers(runner)` queries `runner.Output(i).PackedSize()` rather than `outSpecs[i].Type.NumElements()` to allocate `boxes`, `classes`, `scores`, and `counts` at their true compiled byte sizes.
3. **Embedded label loading:** When `-labels` is omitted, `loadModelLabels` inspects `eng.ParsedMetadata()` and reads `labelmap.txt` via `eng.AssociatedFile`.
4. **Coordinate restoration:** `decodeRunnerDetections` passes the four float32 slices through `vision.DecodeDetections` and `tensor.NMS`, and `vision.UnletterboxBox` maps detections from the padded `320x320` input space back onto the full `640x360` video frame before [draw.go](./draw.go) paints overlays.

Any 4-output TFLite SSD model exporting `[boxes, classes, scores, count]` (such as metadata-embedded SSD MobileNetV1) runs through the same code path.

## Run the example

You need Go `1.26.2` or newer and `ffmpeg` on `PATH` (for example `sudo apt install ffmpeg` on Ubuntu/WSL or `brew install ffmpeg` on macOS). Run the commands below from the repository root (if your working directory is `examples/video-annotate/`, replace `go run ./examples/video-annotate` with `go run .`).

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

On the first run without `-lib` or `LITERT_LIB`, `litert.WithAutoFetch()` downloads and caches LiteRT `2.4.1` shared libraries automatically, then prints the model's signature and metadata:

```text
LiteRT ABI: 1.7.0
Model: /tmp/litert-video/efficientdet_lite0.tflite

Signature [0] <placeholder signature>(serving_default_images:0: u8[1, 320, 320, 3]) -> (StatefulPartitionedCall:3: f32[], StatefulPartitionedCall:2: f32[], StatefulPartitionedCall:1: f32[], StatefulPartitionedCall:0: f32[]):
  input[0] "serving_default_images:0" dtype=u8 shape=[1, 320, 320, 3] quant=(scale=0.0078125, zp=127)
  output[0] "StatefulPartitionedCall:3" dtype=f32 shape=[]
  output[1] "StatefulPartitionedCall:2" dtype=f32 shape=[]
  output[2] "StatefulPartitionedCall:1" dtype=f32 shape=[]
  output[3] "StatefulPartitionedCall:0" dtype=f32 shape=[]

TFLITE_METADATA:
  name="EfficientDet Lite0 V1" version="v1" author="TensorFlow" license="Apache License. Version 2.0 http://www.apache.org/licenses/LICENSE-2.0."
...
Associated Files:
  labelmap.txt (661 bytes)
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

When encoding finishes, summary statistics print to `stderr` (timing and detection totals vary by host CPU/GPU, model, and input clip):

```text
Annotated 125 frames (640x360, 181 detections) in 3.32s (37.6 FPS)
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

[main.go](./main.go) separates model setup (`openEngine`, `allocOutputBuffers`, `loadModelLabels`) from the per-frame loop (`annotateStream`), while [draw.go](./draw.go) handles color selection, bounding boxes, and 5x7 bitmap label rendering.

### Step 1 — Open the model and select accelerators

`openEngine` builds the `litert.OpenOption` slice from CLI flags, configures accelerator bitmasks and CPU threads, and opens the `.tflite` model:

```go
func openEngine(ctx context.Context, cfg config) (*litert.Engine, error) {
	accel := litert.AccelCPU
	if cfg.useGPU {
		accel |= litert.AccelGPU
	}
	opts := []litert.OpenOption{
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: cfg.threads}),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if cfg.libDir != "" {
		opts = append(opts, litert.WithLibDir(cfg.libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}
	return litert.Open(ctx, cfg.modelPath, opts...)
}
```

Setting `litert.LogWarning` suppresses verbose informational logs during streaming runs, and combining `AccelCPU | AccelGPU` under `-gpu` lets LiteRT compile eligible ops on GPU while keeping CPU XNNPACK fallback active.

### Step 2 — Validate signatures, allocate `Runner` and output slices, and load labels

Unlike one-shot `eng.Run`, which creates and destroys temporary buffers on every call, `eng.NewRunner()` allocates input and output `TensorBuffer` handles once and pins FFI argument slots for the duration of the stream:

```go
sig := eng.DefaultSignature()
inSpecs := sig.Inputs()
if len(inSpecs) == 0 || len(inSpecs[0].Type.Shape) < 4 {
	return fmt.Errorf("expected NHWC 4D input tensor")
}
inSpec := inSpecs[0]
outSpecs := sig.Outputs()
if len(outSpecs) < 3 {
	return fmt.Errorf("expected >= 3 detection output tensors, got %d", len(outSpecs))
}

runner, err := eng.NewRunner()
if err != nil {
	return err
}
defer func() { _ = runner.Close() }()

bufs, err := allocOutputBuffers(runner)
if err != nil {
	return err
}
labels := loadModelLabels(eng, cfg.labels)
```

Because SSD post-processing outputs report empty `shape=[]` in signature metadata, `allocOutputBuffers` inspects each allocated `TensorBuffer` with `runner.Output(i).PackedSize()` and divides by 4 bytes per `float32`:

```go
func allocOutputBuffers(runner *litert.Runner) (*outputBuffers, error) {
	numOut := runner.NumOutputs()
	if numOut < 3 {
		return nil, fmt.Errorf("expected >= 3 detection output tensors, got %d", numOut)
	}
	sizes := make([]int, numOut)
	for i := range numOut {
		sz, err := runner.Output(i).PackedSize()
		if err != nil {
			return nil, fmt.Errorf("output[%d] packed size: %w", i, err)
		}
		if sz == 0 || sz%4 != 0 {
			return nil, fmt.Errorf("output[%d] invalid float32 byte size %d", i, sz)
		}
		sizes[i] = int(sz / 4)
	}
	bufs := &outputBuffers{
		boxes:   make([]float32, sizes[0]),
		classes: make([]float32, sizes[1]),
		scores:  make([]float32, sizes[2]),
	}
	if len(sizes) >= 4 {
		bufs.counts = make([]float32, sizes[3])
	}
	return bufs, nil
}
```

`loadModelLabels` reads `-labels` from disk if provided, or falls back to `eng.ParsedMetadata()` and `eng.AssociatedFile` to load embedded `TENSOR_AXIS_LABELS` or `TENSOR_VALUE_LABELS`.

### Step 3 — Letterbox preprocessing and input writes

`preCfg` configures `vision.ResizeLetterbox` with gray `RGB(114, 114, 114)` padding sized to the model's NHWC `[height, width]` dimensions so non-square `640x360` video frames scale into square `320x320` tensors without stretching vehicles:

```go
preCfg := vision.Config{
	Width:         int(inSpec.Type.Shape[2]),
	Height:        int(inSpec.Type.Shape[1]),
	ResizeMode:    vision.ResizeLetterbox,
	Interpolation: vision.InterpBilinear,
	PadColor:      color.RGBA{R: 114, G: 114, B: 114, A: 255},
}
```

`writePreprocessed` dispatches on `inSpec.Type.ElementType` (`uint8`, `int8`, or `float32`), writes the converted pixels directly into `runner.Input(0)` via `litert.WriteSlice`, and returns `vision.LetterboxInfo` for coordinate restoration:

```go
func writePreprocessed(
	buf *litert.TensorBuffer,
	img image.Image,
	cfg vision.Config,
	dtype litert.ElementType,
) (vision.LetterboxInfo, error) {
	switch dtype {
	case litert.ElementUInt8:
		data, lb, err := vision.PreprocessUint8(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	case litert.ElementInt8:
		data, lb, err := vision.PreprocessInt8(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	case litert.ElementFloat32:
		data, lb, err := vision.PreprocessFloat32(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	default:
		return vision.LetterboxInfo{}, fmt.Errorf("unsupported input element type %s", dtype)
	}
}
```

### Step 4 — Execute inference, read outputs, and apply NMS

After `runner.Run(ctx)` completes, `decodeRunnerDetections` copies all four output tensors into the pre-allocated slices using `litert.ReadSliceInto`, discards detections below `-threshold` via `vision.DecodeDetections`, and suppresses overlapping candidate boxes with `tensor.NMS`:

```go
func decodeRunnerDetections(
	runner *litert.Runner,
	bufs *outputBuffers,
	threshold float32,
	iouThresh float32,
) ([]tensor.Detection, error) {
	if err := litert.ReadSliceInto(runner.Output(0), bufs.boxes); err != nil {
		return nil, err
	}
	if err := litert.ReadSliceInto(runner.Output(1), bufs.classes); err != nil {
		return nil, err
	}
	if err := litert.ReadSliceInto(runner.Output(2), bufs.scores); err != nil {
		return nil, err
	}
	numDet := len(bufs.scores)
	if bufs.counts != nil && runner.NumOutputs() >= 4 {
		if err := litert.ReadSliceInto(runner.Output(3), bufs.counts); err == nil && len(bufs.counts) > 0 {
			numDet = min(numDet, int(bufs.counts[0]))
		}
	}
	dets, err := vision.DecodeDetections(bufs.boxes, bufs.classes, bufs.scores, numDet, threshold)
	if err != nil {
		return nil, err
	}
	return tensor.NMS(dets, iouThresh), nil
}
```

### Step 5 — Unletterbox coordinates and render overlays

For each surviving detection, `annotateStream` calls `vision.UnletterboxBox(d.Box, lb)` to undo the top and bottom letterbox padding and map normalized `[YMin, XMin, YMax, XMax]` boxes back onto the `640x360` video coordinates.

Overlay helpers in [draw.go](./draw.go) paint boxes and tags directly into `img.Pix`:

- `classColor` selects a deterministic color per class index from a 12-color palette (`detectionPalette`).
- `drawDetection` draws a 2 px outline (or 3 px when width is `>= 720`), places a filled tag pill above the top-left corner (tucking inside the box when near the top edge), and selects black or white text from background luminance (`0.299*R + 0.587*G + 0.114*B > 160`).
- `drawText` renders `"<label> <score>"` using the built-in 5x7 ASCII bitmap table (`font5x7`) scaled at `1x` (`< 480px`) or `2x` (`>= 480px`).

### Step 6 — Stream raw frames across `stdin` and `stdout`

`annotateStream` owns the frame loop over `io.Reader` and `io.Writer`, reusing a single `width * height * 3` byte slice across all frames:

```go
func annotateStream(
	in io.Reader,
	out io.Writer,
	width int,
	height int,
	detect func(img *image.RGBA) ([]tensor.Detection, vision.LetterboxInfo, error),
	labels []string,
) (frames, totalDets int, err error) {
	if width <= 0 || height <= 0 {
		return 0, 0, fmt.Errorf("invalid frame dimensions %dx%d", width, height)
	}
	rawRGB := make([]byte, width*height*3)
	for {
		if _, readErr := io.ReadFull(in, rawRGB); readErr != nil {
			if errors.Is(readErr, io.EOF) || errors.Is(readErr, io.ErrUnexpectedEOF) {
				return frames, totalDets, nil
			}
			return frames, totalDets, fmt.Errorf("read frame %d: %w", frames, readErr)
		}

		img, frameErr := vision.FromRGB(rawRGB, width, height, 0)
		if frameErr != nil {
			return frames, totalDets, fmt.Errorf("frame %d: %w", frames, frameErr)
		}

		dets, lb, detErr := detect(img)
		if detErr != nil {
			return frames, totalDets, fmt.Errorf("detect frame %d: %w", frames, detErr)
		}
		for _, d := range dets {
			unboxed := vision.UnletterboxBox(d.Box, lb)
			drawDetection(img, unboxed, resolveLabel(labels, d.ClassID), d.Score, classColor(d.ClassID))
		}
		totalDets += len(dets)

		if _, writeErr := out.Write(img.Pix); writeErr != nil {
			return frames, totalDets, fmt.Errorf("write frame %d: %w", frames, writeErr)
		}
		frames++
	}
}
```

When `ffmpeg` finishes decoding and closes `stdin`, `io.ReadFull` returns `io.EOF` (or `io.ErrUnexpectedEOF` on an incomplete trailing buffer) and `annotateStream` exits cleanly. `run` then prints frame count and throughput to `os.Stderr` so `stdout` carries only raw `rgba` bytes, while accepting `in`, `out`, and `detect` parameters lets [draw_test.go](./draw_test.go) test the streaming loop without invoking `ffmpeg`.

## Verification and related examples

Run the unit tests covering stream filtering, box rendering, and label parsing with race detection enabled:

```sh
go test -race -v ./examples/video-annotate/...
```

For related vision and performance patterns, see:

- [detect-objects](../detect-objects/README.md) — single-image SSD object detection with `Engine.Run`
- [video-frames](../video-frames/README.md) — synthetic RGB frame throughput benchmarking with `Runner`
- [inspect](../inspect/README.md) — tensor shapes, quantization parameters, and embedded `.tflite` metadata inspection
- [zerocopy](../zerocopy/README.md) — eliminating input and output slice copies via 64-byte aligned `AllocHostBuffer`
