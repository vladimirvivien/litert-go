# Detect Objects & Stream Video Frames

Build both single-image object detectors and steady-state video frame pipelines in Go. In Part 1, you bind `pipeline.Image` with letterboxing and `pipeline.SSD` for automatic coordinate restoration, NMS, and label resolution. In Part 2, you switch to direct `litert.Runner` loops (`examples/video-frames`) or `pipeline.New(runner, ...)` (`examples/video-annotate`) for continuous RGB, RGBA, and YCbCr420 video streams.

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~10 min</span>
  <span class="lrt-pill lrt-pill--emerald">Object Detection &amp; Video</span>
  <span class="lrt-pill lrt-pill--amber">Letterbox + NMS</span>
  <span class="lrt-pill lrt-pill--violet">Zero-Alloc Runner</span>
</div>

---

## Part 1 — Letterbox Object Detection on Images (`pkg/pipeline`)

Object detectors preserve aspect ratios best inside a letterboxed canvas (`vision.ResizeLetterbox`). When you pair `pipeline.Image(pipeline.Resize(vision.ResizeLetterbox), ...)` with `pipeline.SSD(...)`, the pipeline automatically applies embedded `BoundingBoxProperties` coordinate layouts (`BOUNDARIES`, `UPPER_LEFT`, `CENTER`, `RATIO`/`PIXEL`), runs `tensor.NMS`, maps kept boxes back from letterboxed input space to normalized `[0, 1]` source-image coordinates via `vision.UnletterboxBox`, and resolves embedded or file labels. See [`examples/detect-objects/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go):

```go
detect, err := pipeline.New(eng,
	pipeline.Image(
		pipeline.Resize(vision.ResizeLetterbox),
		pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
	),
	pipeline.SSD(
		pipeline.Threshold(0.45),
		pipeline.NMS(0.50),
		pipeline.LabelsFile(labelsPath),
	),
)
if err != nil {
	log.Fatal(err)
}

dets, err := detect.Run(ctx, img)
if err != nil {
	log.Fatal(err)
}
for _, d := range dets {
	fmt.Printf("%-20s score=%.3f box=[%.3f, %.3f, %.3f, %.3f]\n",
		d.Label, d.Score, d.Box.YMin, d.Box.XMin, d.Box.YMax, d.Box.XMax)
}
```

Need a two-stage detect-then-classify workflow? Crop any detected box directly in Go with `crop := vision.CropBox(img, d.Box)` and pass `crop` into a second `pipeline.Run(ctx, crop)` call.

Run the complete CLI implementation in [`examples/detect-objects`](https://github.com/vladimirvivien/litert-go/blob/main/examples/detect-objects/main.go):

```bash
go run ./examples/detect-objects -model path/to/ssd.tflite -image path/to/scene.jpg -labels path/to/labels.txt -threshold 0.45 -iou 0.50
```

---

## Part 2 — Continuous Video Frame Pipelines with `Runner`

One-shot `eng.Run` allocates temporary input and output `TensorBuffer` handles on every call. When processing live video frames from a camera, decoder, or `ffmpeg` pipe, allocate buffers once with `eng.NewRunner()` and either wrap `runner` in `pipeline.New(runner, ...)` (see [`examples/video-annotate/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-annotate/main.go)) or drive the buffer methods directly (see [`examples/video-frames/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/video-frames/main.go)).

### Adapt Raw Camera Planes

`pkg/vision` converts raw video frames without extra codec dependencies:

| Function | Input Format | Return Type |
|---|---|---|
| `vision.FromRGB(data, w, h, stride)` | Packed 24-bit RGB | `*image.RGBA` |
| `vision.FromRGBA(data, w, h, stride)` | Packed 32-bit RGBA | `*image.RGBA` |
| `vision.FromYCbCr420(y, cb, cr, w, h, yStride, cStride)` | Planar YUV 4:2:0 | `*image.YCbCr` |

### Steady-State Video Frame Loop (Lower-Level `Runner`)

Create the `Runner` once, write preprocessed pixels into `runner.Input(0)` using its `WriteSlice` method, call `runner.Run(ctx)`, and read results directly into a pre-allocated slice via `runner.Output(0).ReadSliceInto`:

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
	if err := runner.Input(0).WriteSlice(pixels); err != nil {
		log.Fatal(err)
	}
	if err := runner.Run(ctx); err != nil {
		log.Fatal(err)
	}
	if err := runner.Output(0).ReadSliceInto(outFloat); err != nil {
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
