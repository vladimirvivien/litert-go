# detect-objects

Preprocesses an image with letterboxing, executes an SSD-style object detection `.tflite` pipeline with non-maximum suppression (NMS), and prints unletterboxed bounding boxes in normalized source-image coordinates.

## What this example shows

The program connects `pkg/vision`, `pkg/litert`, and `pkg/pipeline`:

- `vision.DecodeBytes` to decode PNG or JPEG bytes
- `pipeline.Image(pipeline.Resize(vision.ResizeLetterbox), pipeline.PadColor(...))` to letterbox frames directly into mapped native input memory while tracking per-run `LetterboxInfo`
- `pipeline.SSD(pipeline.Threshold(...), pipeline.NMS(...), pipeline.LabelsFile(...))` to decode 2-output MediaPipe anchor-based models (`DETECTOR_METADATA`) and 3- or 4-output TFLite SSD models (honoring `BoundingBoxProperties`), filter confidence scores, apply `tensor.NMS`, restore source-image box coordinates via `vision.UnletterboxBox`, and resolve external or embedded labels automatically

## Prerequisites

Install Go `1.27` or newer and supply a `.tflite` object detection model outputting TFLite SSD detection tensors plus a PNG or JPEG image.

## Flags

Specify `-model` and `-image`, and tune confidence or NMS IoU filtering with optional flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to an object detection `.tflite` model. |
| `-image` | `""` (required) | Path to a PNG or JPEG image file. |
| `-labels` | `""` | Optional newline-separated label file; falls back to embedded model labels when present. |
| `-threshold` | `0.45` | Minimum detection confidence score. |
| `-iou` | `0.50` | Intersection-over-Union threshold for `tensor.NMS`. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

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

`detect-objects` supports both 2-output MediaPipe anchor-based SSD models (with embedded `DETECTOR_METADATA`, such as Hugging Face `litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0` and `MediaPipe-ObjectDetector-SSD-MobileNet-V2`) and 3- or 4-output TFLite SSD detection models (including reordered EfficientDet-Lite signatures inferred via tensor shapes and `TFLITE_METADATA`).
