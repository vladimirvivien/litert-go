# classify-image

Preprocesses a PNG or JPEG image using a metadata-driven `pkg/pipeline` image classifier and prints the top-K predicted classes.

## What this example shows

The program uses `pkg/pipeline` on top of `pkg/litert` and `pkg/vision`:

- `vision.DecodeBytes` to decode raw PNG or JPEG image bytes
- `pipeline.New(eng, pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)), pipeline.Scores(...))` to auto-configure target input size, element dtype (`u8`, `i8`, `f32`), `TFLITE_METADATA` normalization stats, embedded label lookup, and softmax/dequantization
- `classify.Run(ctx, img)` for imperative inference returning top-K `[]vision.Classification`

## Prerequisites

Install Go `1.27` or newer and supply both a 4D NHWC `.tflite` image classification model (for example MobileNetV2 or EfficientNet-Lite) and a PNG or JPEG input image.

## Flags

Specify `-model` and `-image`, with optional overrides for labels, prediction count, threads, and runtime path:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to an image classification `.tflite` model. |
| `-image` | `""` (required) | Path to a PNG or JPEG image file. |
| `-labels` | `""` | Optional newline-separated label file; falls back to embedded model labels when present. |
| `-topk` | `5` | Number of top-scoring predictions to print. |
| `-threads` | `4` | CPU XNNPACK thread count. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Pass a classification model and an input image from the repository root:

```sh
go run ./examples/classify-image -model /path/to/mobilenet.tflite -image /path/to/photo.jpg -labels /path/to/labels.txt -topk 5
```

## Example output

Each prediction line prints the zero-based class index, label name (or `class_<index>` if no labels are found), and score (scores and labels depend on your model and image):

```text
[285] Egyptian cat                   0.8421
[281] tabby                          0.0913
[282] tiger cat                      0.0418
[287] lynx                           0.0085
[277] red fox                        0.0021
```

## Notes

`classify-image` requires a 3D or 4D NHWC image input tensor. When `-labels` is omitted (`""`), `pipeline.Scores` inspects `TFLITE_METADATA` and trailing ZIP entries for `TENSOR_AXIS_LABELS` or `TENSOR_VALUE_LABELS` files automatically. For manual lower-level buffer handling, see [video-frames](../video-frames/README.md).
