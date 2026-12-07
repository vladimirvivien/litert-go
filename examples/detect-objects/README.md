# detect-objects

Preprocesses an image with letterboxing, executes an SSD-style object detection `.tflite` model, applies non-maximum suppression (NMS), and maps bounding boxes back to source image coordinates.

## What this example shows

The program demonstrates end-to-end object detection preprocessing and postprocessing across `pkg/vision`, `pkg/tensor`, and `pkg/litert`:

- `vision.DecodeBytes` and `vision.PreprocessUint8` / `PreprocessInt8` / `PreprocessFloat32` configured with `vision.ResizeLetterbox` and `RGB(114, 114, 114)` padding
- `eng.Run` and `litert.OutputSlice[float32]` to extract boxes, class IDs, scores, and optional detection counts
- `vision.DecodeDetections` to filter predictions below `-threshold`
- `tensor.NMS` to suppress overlapping boxes using `-iou`
- `vision.UnletterboxBox` to convert normalized letterbox `[YMin, XMin, YMax, XMax]` coordinates back to `[0, 1]` source image coordinates
- `eng.ParsedMetadata()` / `eng.AssociatedFile` automatic embedded label fallback when `-labels` is omitted

## Prerequisites

Install Go `1.26.2` or newer and supply a `.tflite` object detection model outputting TFLite SSD detection tensors plus a PNG or JPEG image.

## Flags

Specify `-model` and `-image`, and tune confidence or NMS IoU filtering with optional flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to an object detection `.tflite` model. |
| `-image` | `""` (required) | Path to a PNG or JPEG image file. |
| `-labels` | `""` | Optional newline-separated label file; falls back to embedded model labels when present. |
| `-threshold` | `0.45` | Minimum detection confidence score. |
| `-iou` | `0.50` | Intersection-over-Union threshold for `tensor.NMS`. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

## Run

Run against an SSD `.tflite` model and an input image:

```sh
go run ./examples/detect-objects -model /path/to/ssd_mobilenet.tflite -image /path/to/scene.jpg -threshold 0.45 -iou 0.50
```

## Example output

Detections surviving score filtering and NMS print with unletterboxed normalized `[YMin, XMin, YMax, XMax]` coordinates (labels, scores, and coordinates depend on your model and image):

```text
dog                  score=0.912 box=[0.214, 0.138, 0.879, 0.542]
bicycle              score=0.784 box=[0.302, 0.411, 0.845, 0.918]
```

## Notes

`detect-objects` expects a 4D NHWC input tensor and at least 3 `float32` output tensors ordered as `[boxes, classes, scores]` (with an optional 4th `num_detections` scalar tensor).
