# embed-images

Extracts L2-normalized visual embeddings from PNG or JPEG images using a `.tflite` image embedder model (defaulting to Google's MediaPipe MobileNetV3-Small on Hugging Face) and ranks candidate images by cosine similarity against a query image.

## What this example shows

The program connects `pkg/libfetch`, `pkg/modelfetch`, `pkg/vision`, `pkg/litert`, `pkg/pipeline`, and `pkg/tensor`:

- `libfetch.Fetch` and `modelfetch.Fetch` to stage the LiteRT runtime and `litert-community/MediaPipe-ImageEmbedder-MobileNet-V3-Small/mobilenet_v3_small.tflite` automatically (or use local paths when provided)
- `eng.NewRunner()` to pre-allocate and reuse native tensor buffers across the query image and every candidate image
- `pipeline.New(runner, pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)), pipeline.Embedding(pipeline.L2Normalize()))` to apply embedded `TFLITE_METADATA` normalization stats (`224x224` RGB) and return unit-length `1024`-dimensional `[]float32` embeddings
- `tensor.CosineSimilarity` to score and rank candidate images against the query image

## Prerequisites

Install Go `1.27` or newer and supply a query PNG/JPEG image plus one or more candidate image files or directories.

## Flags

Pass `-query` followed by one or more candidate image files or directories:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-query` | `""` (required) | Path to the query PNG or JPEG image. |
| `-model` | `litert-community/MediaPipe-ImageEmbedder-MobileNet-V3-Small/mobilenet_v3_small.tflite` | Local `.tflite` path, Hugging Face reference (`owner/repo/model.tflite`), or HTTP(S) URL. |
| `-threads` | `4` | CPU XNNPACK thread count. |
| `-gpu` | `false` | Enable `litert.AccelGPU` alongside `litert.AccelCPU` fallback. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Run

Compare a query image against individual candidate images or a directory of photos from the repository root:

```sh
go run ./examples/embed-images -query /path/to/query.jpg /path/to/photo1.jpg /path/to/photo2.jpg
```

Or scan a directory of PNG/JPEG files:

```sh
go run ./examples/embed-images -query /path/to/query.jpg /path/to/photos/
```

To run strictly offline against pre-staged local files:

```sh
go run ./examples/embed-images -model /path/to/mobilenet_v3_small.tflite -lib /path/to/litert -query /path/to/query.jpg /path/to/photos/
```

## Example output

Candidates print ordered by descending cosine similarity (`1.0000` is identical; scores depend on your model and images):

```text
Embedding dim=1024, query=query.png
  1.  0.8857  similar.png
  2.  0.1970  different.png
```

## Notes

`embed-images` works with any 4D NHWC `.tflite` image embedder model outputting `float32`, `uint8`, or `int8` feature vectors. For in-memory `litert.OpenBytes` loading over numeric `[]float32` feature vectors using the committed `testdata/simple_l2_norm.tflite` fixture, see [embed-search](../embed-search/README.md).
