# Detect Objects & Stream Video Frames

Build both single-image object detectors and steady-state video frame pipelines in Go. You letterbox images without distorting aspect ratios, suppress duplicate bounding boxes with `tensor.NMS`, restore original image coordinates via `vision.UnletterboxBox`, and switch to `eng.NewRunner()` for high-FPS raw RGB, RGBA, and YCbCr420 frame loops.

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~10 min</span>
  <span class="lrt-pill lrt-pill--emerald">Object Detection &amp; Video</span>
  <span class="lrt-pill lrt-pill--amber">Letterbox + NMS</span>
  <span class="lrt-pill lrt-pill--violet">Zero-Alloc Runner</span>
</div>

---

## Part 1 — Letterbox Object Detection on Images

Object detectors perform best when source images keep their aspect ratio inside a padded canvas (`vision.ResizeLetterbox`). Both `vision.PreprocessUint8`, `vision.PreprocessInt8`, and `vision.PreprocessFloat32` return a `vision.LetterboxInfo` struct describing the applied scale and border padding (`PadX`, `PadY`). See the complete runnable program in [`examples/detect-objects/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go).

```go
cfg := vision.Config{
	Width:      int(inSpec.Type.Shape[2]),
	Height:     int(inSpec.Type.Shape[1]),
	ResizeMode: vision.ResizeLetterbox,
	PadColor:   color.RGBA{R: 114, G: 114, B: 114, A: 255},
}

var inVal any
var lb vision.LetterboxInfo
switch inSpec.Type.ElementType {
case litert.ElementUInt8:
	inVal, lb, err = vision.PreprocessUint8(img, cfg)
case litert.ElementInt8:
	inVal, lb, err = vision.PreprocessInt8(img, cfg)
default:
	inVal, lb, err = vision.PreprocessFloat32(img, cfg)
}
if err != nil {
	log.Fatal(err)
}
```

### Decode Boxes, Apply NMS, and Unletterbox

Standard TFLite SSD detection signatures emit four tensors: `[boxes, classes, scores, count]`. Pass those float32 slices to `vision.DecodeDetections`, filter overlapping predictions with `tensor.NMS`, and map each kept box back into the source image coordinate space with `vision.UnletterboxBox`:

```go
outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: inVal})
if err != nil {
	log.Fatal(err)
}

outSpecs := sig.Outputs()
boxes, err := litert.OutputSlice[float32](outputs, outSpecs[0].Name)
if err != nil {
	log.Fatal(err)
}
classes, err := litert.OutputSlice[float32](outputs, outSpecs[1].Name)
if err != nil {
	log.Fatal(err)
}
scores, err := litert.OutputSlice[float32](outputs, outSpecs[2].Name)
if err != nil {
	log.Fatal(err)
}
numDet := len(scores)
if len(outSpecs) >= 4 {
	if cnt, cErr := litert.OutputSlice[float32](outputs, outSpecs[3].Name); cErr == nil && len(cnt) > 0 {
		numDet = min(numDet, int(cnt[0]))
	}
}

dets, err := vision.DecodeDetections(boxes, classes, scores, numDet, 0.45)
if err != nil {
	log.Fatal(err)
}
dets = tensor.NMS(dets, 0.50)

for _, d := range dets {
	box := vision.UnletterboxBox(d.Box, lb)
	fmt.Printf("class=%d score=%.3f box=[%.3f, %.3f, %.3f, %.3f]\n",
		d.ClassID, d.Score, box.YMin, box.XMin, box.YMax, box.XMax)
}
```

Run the complete CLI implementation in [`examples/detect-objects`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go):

```bash
go run ./examples/detect-objects -model path/to/ssd.tflite -image path/to/scene.jpg -labels path/to/labels.txt -threshold 0.45 -iou 0.50
```

---

## Part 2 — Continuous Video Frame Pipelines with `Runner`

One-shot `eng.Run` allocates temporary input and output `TensorBuffer` handles on every call. When processing live video frames from a camera, decoder, or V4L2 capture stream, allocate buffers once with `eng.NewRunner()` and reuse them across every frame. See the complete runnable program in [`examples/video-frames/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go).

### Adapt Raw Camera Planes

`pkg/vision` converts raw video frames without extra codec dependencies:

| Function | Input Format | Return Type |
|---|---|---|
| `vision.FromRGB(data, w, h, stride)` | Packed 24-bit RGB | `*image.RGBA` |
| `vision.FromRGBA(data, w, h, stride)` | Packed 32-bit RGBA | `*image.RGBA` |
| `vision.FromYCbCr420(y, cb, cr, w, h, yStride, cStride)` | Planar YUV 4:2:0 | `*image.YCbCr` |

### Steady-State Video Frame Loop

Create the `Runner` once, write preprocessed pixels into `runner.Input(0)` using `litert.WriteSlice`, call `runner.Run(ctx)`, and read results directly into a pre-allocated slice via `litert.ReadSliceInto`:

```go
runner, err := eng.NewRunner()
if err != nil {
	log.Fatal(err)
}
defer func() { _ = runner.Close() }()

sig := eng.DefaultSignature()
inSpec, outSpec := sig.Inputs()[0], sig.Outputs()[0]
cfg := vision.Config{
	Width:         int(inSpec.Type.Shape[2]),
	Height:        int(inSpec.Type.Shape[1]),
	Interpolation: vision.InterpBilinear,
}

outElems, _ := outSpec.Type.NumElements()
outFloat := make([]float32, outElems)

for _, rawRGB := range frameStream {
	img, err := vision.FromRGB(rawRGB, 640, 480, 0)
	if err != nil {
		log.Fatal(err)
	}

	pixels, _, err := vision.PreprocessFloat32(img, cfg)
	if err != nil {
		log.Fatal(err)
	}
	if err := litert.WriteSlice(runner.Input(0), pixels); err != nil {
		log.Fatal(err)
	}
	if err := runner.Run(ctx); err != nil {
		log.Fatal(err)
	}
	if err := litert.ReadSliceInto(runner.Output(0), outFloat); err != nil {
		log.Fatal(err)
	}
}
```

`runner.Run(ctx)` pins its FFI argument slots at construction, executing repeated invocations with zero heap allocations on `context.Background()`. See [Zero-Copy Host Buffers](engine-and-runner.md#zero-copy-host-buffers) to eliminate the input/output memcpy altogether using 64-byte aligned Go slices.

Run [`examples/video-frames`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go) to measure synthetic RGB frame throughput on any 4D NHWC vision model:

```bash
go run ./examples/video-frames -model path/to/mobilenet_v2.tflite -width 640 -height 480 -frames 120
```

*(Sample format; host-specific frame rates differ by CPU and model.)*

```text
Processed 120 frames in 1.482s (81.0 FPS)
```

## Next Steps

* Process WAV files and log-mel spectrograms in [Process Audio & Extract Log-Mel Spectrograms](tutorial-audio-dsp.md).
* Inspect [Engine & Runner](engine-and-runner.md) for dynamic input shapes (`litert.WithInputShapes`) and named tensor access (`InputByName` / `OutputByName`).
