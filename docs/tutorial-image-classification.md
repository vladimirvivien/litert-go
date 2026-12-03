# Classify Images with LiteRT and Go

Run quantized or float32 image classification models directly inside a Go binary without external inference services or Python runtimes. You decode a JPEG or PNG image with `pkg/vision`, inspect model tensor specs from `eng.DefaultSignature()`, run inference with `eng.Run`, and rank Top-K predictions. The complete runnable CLI lives in [`examples/classify-image/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-image/main.go).

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~5 min</span>
  <span class="lrt-pill lrt-pill--emerald">Computer Vision</span>
  <span class="lrt-pill lrt-pill--amber">MobileNetV2 / EfficientNet-Lite</span>
  <span class="lrt-pill lrt-pill--violet">CPU or GPU</span>
</div>

---

## Step 1 — Create Your Go Module

Initialize a new module and install `litert-go`:

```bash
mkdir image-classifier
cd image-classifier
go mod init image-classifier
go get github.com/vladimirvivien/litert-go@latest
```

---

## Step 2 — Decode the Image and Open the Engine

Use `vision.DecodeBytes` to turn PNG or JPEG bytes into a standard `image.Image`. Open your `.tflite` model with `litert.Open`, passing `litert.WithAutoFetch()` (or `litert.WithLibDir`) so `libLiteRt` downloads automatically if not already present.

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"os"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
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

	labels := loadLabels(*labelsPath)
	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
	}

	opts := []litert.OpenOption{
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: *threads}),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if *libDir != "" {
		opts = append(opts, litert.WithLibDir(*libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, *modelPath, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()
```

---

## Step 3 — Match Input Shape and Quantization Type

Image classifiers use either `uint8`, `int8`, or `float32` NHWC inputs (`[1, height, width, 3]`). Read `sig.Inputs()[0]` from `eng.DefaultSignature()` so `preprocessInput` adapts automatically to any model variant:

```go
	sig := eng.DefaultSignature()
	inSpec := sig.Inputs()[0]
	if len(inSpec.Type.Shape) < 4 {
		return fmt.Errorf("expected NHWC 4D input shape, got %v", inSpec.Type.Shape)
	}
	height, width := int(inSpec.Type.Shape[1]), int(inSpec.Type.Shape[2])
	inVal, err := preprocessInput(img, width, height, inSpec)
	if err != nil {
		return err
	}
```

Define `preprocessInput` to dispatch center-crop resizing across `uint8`, `int8`, and `float32`:

```go
func preprocessInput(img image.Image, w, h int, sp litert.TensorSpec) (any, error) {
	cfg := vision.Config{
		Width:      w,
		Height:     h,
		ResizeMode: vision.ResizeCenterCrop,
	}
	switch sp.Type.ElementType {
	case litert.ElementUInt8:
		data, _, err := vision.PreprocessUint8(img, cfg)
		return data, err
	case litert.ElementInt8:
		data, _, err := vision.PreprocessInt8(img, cfg)
		return data, err
	case litert.ElementFloat32:
		data, _, err := vision.PreprocessFloat32(img, cfg)
		return data, err
	default:
		return nil, fmt.Errorf("unsupported input element type %s", sp.Type.ElementType)
	}
}
```

`vision.PreprocessFloat32` defaults `Std` to `{255, 255, 255}` when zero-valued, scaling pixels into `[0, 1]`. For ImageNet models expecting `[-1, 1]`, set `Mean: [3]float32{127.5, 127.5, 127.5}` and `Std: [3]float32{127.5, 127.5, 127.5}`.

---

## Step 4 — Run Inference and Rank Top-K Labels

Execute `eng.Run` with `litert.Inputs`, convert quantized integer outputs back to probabilities using `tensor.DequantizeUint8` or `tensor.DequantizeInt8`, and rank classes with `vision.ClassifyTopK`:

```go
	outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: inVal})
	if err != nil {
		return err
	}

	outSpec := sig.Outputs()[0]
	rawOut, err := outputs.Any(outSpec.Name)
	if err != nil {
		return err
	}
	scores, err := decodeScores(rawOut, outSpec)
	if err != nil {
		return err
	}
	for _, cls := range vision.ClassifyTopK(scores, labels, *topK) {
		fmt.Printf("[%d] %-30s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
	return nil
}

func decodeScores(raw any, sp litert.TensorSpec) ([]float32, error) {
	q := tensor.QuantParams{Scale: sp.Quantization.Scale, ZeroPoint: sp.Quantization.ZeroPoint}
	switch v := raw.(type) {
	case []float32:
		return tensor.Softmax(v), nil
	case []uint8:
		if q.Scale > 0 {
			return tensor.DequantizeUint8(v, q)
		}
		out := make([]float32, len(v))
		for i, b := range v {
			out[i] = float32(b) / 255.0
		}
		return out, nil
	case []int8:
		if q.Scale > 0 {
			return tensor.DequantizeInt8(v, q)
		}
		out := make([]float32, len(v))
		for i, s := range v {
			out[i] = float32(s)
		}
		return tensor.Softmax(out), nil
	default:
		return nil, fmt.Errorf("unexpected output slice type %T", raw)
	}
}

func loadLabels(path string) []string {
	if path == "" {
		return nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	return lines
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

* Move to [Detect Objects & Stream Video Frames](tutorial-object-detection.md) for letterbox coordinates, NMS, and zero-allocation `Runner` video loops.
* Explore all preprocessing options in [Vision, Audio & Tensor](vision-audio-tensor.md).
