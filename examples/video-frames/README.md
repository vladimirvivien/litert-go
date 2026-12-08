# video-frames

Streams synthetic raw RGB video frames through a pre-allocated `litert.Runner` to demonstrate repeated zero-allocation inference loops.

## What this example shows

The program models a camera or decoder loop reusing native tensor buffers across frames:

- `eng.NewRunner()` to pre-allocate input and output `TensorBuffer` handles once
- `vision.FromRGB` to wrap raw interleaved `RGB24` frame bytes as an `image.Image`
- `vision.PreprocessUint8`, `PreprocessInt8`, and `PreprocessFloat32` with `vision.InterpBilinear`
- `runner.Input(0).WriteSlice(...)` and `runner.Output(0).ReadSliceInto(...)` inside the frame loop
- `runner.Run(ctx)` for repeated inference without per-frame runner allocation

## Prerequisites

Install Go `1.27` or newer and provide a 4D NHWC vision `.tflite` model (such as MobileNetV2 or an object/pose model). No camera hardware is required; the program generates synthetic RGB gradients in memory.

## Flags

Pass `-model` and optionally configure the simulated frame resolution and frame count:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a 4D NHWC vision `.tflite` model. |
| `-width` | `640` | Synthetic raw RGB frame width in pixels. |
| `-height` | `480` | Synthetic raw RGB frame height in pixels. |
| `-frames` | `30` | Number of sequential frames to process. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

## Run

Run 30 simulated 640x480 frames through a vision model:

```sh
go run ./examples/video-frames -model /path/to/mobilenet.tflite -width 640 -height 480 -frames 30
```

## Example output

After completing the frame loop, stdout prints the elapsed time and average throughput (host-specific timing values differ):

```text
Processed 30 frames in 420ms (71.4 FPS)
```

## Notes

`video-frames` reuses a single `width * height * 3` RGB byte slice and a single `outFloat` slice across every frame iteration, reading back output data whenever the first output tensor element type is `float32`. For streaming video object detection using `pkg/pipeline` bound onto a reusable `litert.Runner`, see [video-annotate](../video-annotate/README.md).
