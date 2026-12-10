# video-frames

Streams synthetic raw RGB24 video frames through a pre-allocated `litert.Runner`, writing resized pixels directly into mapped native input memory with `buf.ViewWrite` and `vision.Preprocess*Into` for low-allocation inference loops.

For standard image classification, SSD object detection, or end-to-end video tagging, bind the high-level `pkg/pipeline` API onto a `litert.Runner` instead (see [video-annotate](../video-annotate/README.md)). Use the direct buffer loop shown here when driving custom non-pipeline graphs, testing raw frame throughput, or pairing with caller-owned `AllocHostBuffer[T]` memory.

## What this example shows

[main.go](./main.go) models a steady-state camera or video decoder loop reusing both Go frame buffers and native `TensorBuffer` handles across every iteration:

- `eng.NewRunner()` to pre-allocate input and output `TensorBuffer` handles once outside the loop
- Reusable `rawFrame` (`width * height * 3`) and `*image.RGBA` buffers overwritten in place (`copyRGBToRGBA`) across frames
- `runner.Input(0).ViewWrite(...)` paired with `vision.PreprocessUint8Into`, `PreprocessInt8Into`, and `PreprocessFloat32Into` (`vision.InterpBilinear`) to write resized pixels directly into mapped native memory without allocating an intermediate pixel slice
- `runner.Run(ctx)` for repeated inference with zero runner allocation per frame
- `runner.Output(0).ReadSliceInto(outFloat)` into a pre-allocated output slice when output tensor 0 is `float32`

## Prerequisites

Install Go `1.27` or newer and supply a 4D NHWC vision `.tflite` model (such as MobileNetV2, EfficientNet-Lite, or an object detection model). No camera hardware is required; the program generates synthetic RGB gradients in memory.

## Flags

Pass `-model` and optionally configure the simulated frame resolution and frame count:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a 4D NHWC vision `.tflite` model. |
| `-width` | `640` | Synthetic raw RGB frame width in pixels. |
| `-height` | `480` | Synthetic raw RGB frame height in pixels. |
| `-frames` | `30` | Number of sequential frames to process. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Run 30 simulated 640x480 frames through a vision model from the repository root:

```sh
go run ./examples/video-frames -model /path/to/mobilenet.tflite -width 640 -height 480 -frames 30
```

## Example output

After completing the frame loop, `stdout` prints elapsed time and average throughput (host-specific timing values differ by CPU and model):

```text
Processed 30 frames in 420ms (71.4 FPS)
```

## Code walkthrough

`writePreprocessed` maps the native input buffer via `buf.ViewWrite` and writes resized pixels directly into the mapped slice matching the model's `ElementType` (`u8`, `i8`, or `f32`):

```go
func writePreprocessed(buf *litert.TensorBuffer, img image.Image, cfg vision.Config, dtype litert.ElementType) error {
	switch dtype {
	case litert.ElementUInt8:
		return buf.ViewWrite(func(dst []uint8) error {
			_, err := vision.PreprocessUint8Into(dst, img, cfg)
			return err
		})
	case litert.ElementInt8:
		return buf.ViewWrite(func(dst []int8) error {
			_, err := vision.PreprocessInt8Into(dst, img, cfg)
			return err
		})
	case litert.ElementFloat32:
		return buf.ViewWrite(func(dst []float32) error {
			_, err := vision.PreprocessFloat32Into(dst, img, cfg)
			return err
		})
	default:
		return fmt.Errorf("unsupported input element type %s", dtype)
	}
}
```

Inside the frame loop, each frame overwrites the single `*image.RGBA` buffer, runs `writePreprocessed`, invokes `runner.Run(ctx)`, and reads `float32` output values into the pre-allocated `outFloat` slice:

```go
	for frameIdx := range *numFrames {
		fillGradient(rawFrame, *srcWidth, *srcHeight, frameIdx)
		copyRGBToRGBA(rgba, rawFrame, *srcWidth, *srcHeight)

		if wErr := writePreprocessed(runner.Input(0), rgba, cfg, inSpec.Type.ElementType); wErr != nil {
			return fmt.Errorf("write frame %d: %w", frameIdx, wErr)
		}
		if rErr := runner.Run(ctx); rErr != nil {
			return fmt.Errorf("run frame %d: %w", frameIdx, rErr)
		}
		if outSpec.Type.ElementType == litert.ElementFloat32 {
			if rdErr := runner.Output(0).ReadSliceInto(outFloat); rdErr != nil {
				return rdErr
			}
		}
	}
```

## Notes and related examples

When adapting standalone raw camera or decoder buffers from external sources, `pkg/vision` also provides `vision.FromRGB`, `vision.FromRGBA`, and `vision.FromYCbCr420`.

For related video and performance patterns, see:

- [video-annotate](../video-annotate/README.md) — high-level `pkg/pipeline` SSD object detection and box/label tagging over a reusable `litert.Runner`
- [zerocopy](../zerocopy/README.md) — binding 64-byte aligned Go slices directly via `AllocHostBuffer[T]`
- [benchmark](../benchmark/README.md) — measuring warm-up and percentile latency (`min`/`p50`/`mean`/`p95`/`max`) plus accelerator delegation metrics
