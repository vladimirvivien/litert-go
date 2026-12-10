# Classify Images with LiteRT and Go

Run quantized or float32 image classification models locally inside a self-contained Go binary on desktop or edge hardware. You decode a JPEG or PNG image with `pkg/vision`, bind a metadata-driven `pkg/pipeline` classifier (`pipeline.Image` + `pipeline.Scores`) to your `litert.Engine`, and print Top-K predictions. The complete runnable CLI lives in [`examples/classify-image/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go).

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~5 min</span>
  <span class="lrt-pill lrt-pill--emerald">Computer Vision</span>
  <span class="lrt-pill lrt-pill--amber">MobileNetV2 / EfficientNet-Lite</span>
  <span class="lrt-pill lrt-pill--violet">CPU or GPU</span>
</div>

---

## Step 1 — Create Your Go Module

Initialize a new module and install `litert-go` (requires Go `1.27+`):

```bash
mkdir image-classifier
cd image-classifier
go mod init image-classifier
go get github.com/vladimirvivien/litert-go@latest
```

---

## Step 2 — Decode the Image and Open the Engine

Use `vision.DecodeBytes` to turn PNG or JPEG bytes into a standard `image.Image`. Stage the LiteRT runtime with `libfetch.Fetch(ctx, libfetch.LatestVersion)` when neither `-lib` nor `LITERT_LIB` is set, then open your local `.tflite` model with `litert.Open` (stage remote `.tflite` models beforehand with `modelfetch.Fetch` or `examples/modelfetch`):

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "classify-image: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "", "path to image classification .tflite model")
	imagePath := flag.String("image", "", "path to PNG or JPEG image")
	labelsPath := flag.String("labels", "", "optional path to newline-separated label file")
	topK := flag.Int("topk", 5, "number of top predictions to display")
	threads := flag.Int("threads", 4, "CPU thread count")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *imagePath == "" {
		return fmt.Errorf("usage: classify-image -model model.tflite -image photo.jpg [-labels labels.txt]")
	}

	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
	}

	ctx := context.Background()
	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
	}

	eng, err := litert.Open(ctx, *modelPath,
		litert.WithLibDir(dir),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: *threads}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()
```

---

## Step 3 — Construct a Metadata-Driven Pipeline

`pipeline.New` inspects the model's input tensor shape (`[1, H, W, C]`), input and output element types (`u8`, `i8`, or `f32`), and embedded `"TFLITE_METADATA"` (`NormalizationStats`, `ScoreThresholding`, and label files):

```go
	classify, err := pipeline.New(eng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(*topK), pipeline.LabelsFile(*labelsPath)),
	)
	if err != nil {
		return err
	}
```

* When `-labels` is empty (`""`), `pipeline.Scores` automatically reads `TENSOR_AXIS_LABELS` or `TENSOR_VALUE_LABELS` embedded in the `.tflite` ZIP trailer.
* For `float32` models without metadata, `pipeline.Image` scales pixels into `[0, 1]` by default; override explicitly with `pipeline.MeanStd(...)` (e.g. `MeanStd([3]float32{127.5, 127.5, 127.5}, [3]float32{127.5, 127.5, 127.5})` for `[-1, 1]`).
* Preprocessed pixels write directly into mapped native input memory (`Preprocess*Into` + `ViewWrite`), and quantized scores are dequantized and softmax-normalized automatically in `ScoreAuto` mode.

---

## Step 4 — Execute and Print Top-K Predictions

Call `classify.Run(ctx, img)` to run inference and obtain sorted `vision.Classification` results:

```go
	results, err := classify.Run(ctx, img)
	if err != nil {
		return err
	}
	for _, cls := range results {
		fmt.Printf("[%d] %-30s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
	return nil
}
```

---

## Run the Repository Example

Run [`examples/classify-image`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go) directly against any `.tflite` classifier:

```bash
go run ./examples/classify-image -model path/to/mobilenet_v2.tflite -image path/to/photo.jpg -labels path/to/labels.txt -topk 5
```

*(Sample illustration; scores and labels depend on your model and image.)*

```text
[282] tiger cat                      0.6841
[285] Egyptian cat                   0.1932
[281] tabby                          0.0947
[287] lynx                           0.0114
[283] Persian cat                    0.0052
```

## Next Steps

* Move to [Detect Objects & Tag Video Streams](tutorial-object-detection.md) for letterbox coordinates, NMS, and `pkg/pipeline` video tagging over `Runner` and `RunnerPool`.
* Explore every input/output option in the [Pipeline Guide](pipeline.md) or lower-level preprocessing helpers in [Vision, Audio & Tensor](vision-audio-tensor.md).
