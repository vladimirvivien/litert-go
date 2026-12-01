# Classify Images with LiteRT and Go

Run quantized or float32 image classification models directly inside a Go binary without external inference services or Python runtimes. You decode a JPEG or PNG image with `pkg/vision`, inspect model tensor specs from `eng.DefaultSignature()`, run inference with `eng.Run`, and rank Top-K predictions.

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

Use `vision.DecodeBytes` to turn PNG or JPEG bytes into a standard `image.Image`. Open your `.tflite` model with `litert.Open`, passing `litert.WithAutoFetch()` so `libLiteRt` downloads automatically if not already present.

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"log"
	"os"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func main() {
	modelPath := flag.String("model", "mobilenet_v2.tflite", "path to classification .tflite model")
	imagePath := flag.String("image", "photo.jpg", "path to PNG or JPEG image")
	labelsPath := flag.String("labels", "", "optional path to newline-separated labels")
	flag.Parse()

	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		log.Fatalf("read image: %v", err)
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		log.Fatalf("decode image: %v", err)
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, *modelPath,
		litert.WithAutoFetch(),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		log.Fatalf("open engine: %v", err)
	}
	defer func() { _ = eng.Close() }()
```

---

## Step 3 — Match Input Shape and Quantization Type

Image classifiers use either `uint8`, `int8`, or `float32` NHWC inputs (`[1, height, width, 3]`). Read `sig.Inputs()[0]` from `eng.DefaultSignature()` so one helper adapts automatically to any model variant:

```go
	sig := eng.DefaultSignature()
	inSpec := sig.Inputs()[0]
	outSpec := sig.Outputs()[0]

	height, width := int(inSpec.Type.Shape[1]), int(inSpec.Type.Shape[2])
	cfg := vision.Config{
		Width:      width,
		Height:     height,
		ResizeMode: vision.ResizeCenterCrop,
	}

	var inputVal any
	switch inSpec.Type.ElementType {
	case litert.ElementUInt8:
		inputVal, _, err = vision.PreprocessUint8(img, cfg)
	case litert.ElementInt8:
		inputVal, _, err = vision.PreprocessInt8(img, cfg)
	case litert.ElementFloat32:
		inputVal, _, err = vision.PreprocessFloat32(img, cfg)
	default:
		log.Fatalf("unsupported input element type %s", inSpec.Type.ElementType)
	}
	if err != nil {
		log.Fatalf("preprocess: %v", err)
	}
```

`vision.PreprocessFloat32` defaults `Std` to `{255, 255, 255}` when zero-valued, scaling pixels into `[0, 1]`. For ImageNet models expecting `[-1, 1]`, set `Mean: [3]float32{127.5, 127.5, 127.5}` and `Std: [3]float32{127.5, 127.5, 127.5}`.

---

## Step 4 — Run Inference and Rank Top-K Labels

Execute `eng.Run` with `litert.NamedInputs`, convert quantized integer outputs back to probabilities using `tensor.DequantizeUint8` or `tensor.DequantizeInt8`, and rank classes with `vision.ClassifyTopK`:

```go
	outputs, err := eng.Run(ctx, litert.NamedInputs{inSpec.Name: inputVal})
	if err != nil {
		log.Fatalf("run: %v", err)
	}

	scores, err := toProbabilities(outputs[outSpec.Name], outSpec)
	if err != nil {
		log.Fatalf("decode output: %v", err)
	}

	labels := loadLabels(*labelsPath)
	for _, cls := range vision.ClassifyTopK(scores, labels, 5) {
		fmt.Printf("[%d] %-28s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
}

func toProbabilities(raw any, sp litert.TensorSpec) ([]float32, error) {
	q := tensor.QuantParams{
		Scale:     sp.Quantization.Scale,
		ZeroPoint: sp.Quantization.ZeroPoint,
	}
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

var _ image.Image // imported via vision.DecodeBytes
```

*(Note: remove the unused `image` import if you omit `var _ image.Image`.)*

---

## Run the Repository Example

Test this workflow directly against any `.tflite` classifier using [`examples/classify-image`](https://github.com/vladimirvivien/litert-go/tree/main/examples/classify-image):

```bash
go run ./examples/classify-image -model path/to/mobilenet_v2.tflite -image path/to/photo.jpg -labels path/to/labels.txt -topk 5
```

*(Host-specific scores and paths differ.)*

```text
[282] tiger cat                    0.6841
[285] Egyptian cat                 0.1932
[281] tabby                        0.0947
[287] lynx                         0.0114
[283] Persian cat                  0.0052
```

## Next Steps

* Move to [Detect Objects & Stream Video Frames](tutorial-object-detection.md) for letterbox coordinates, NMS, and zero-allocation `Runner` video loops.
* Explore all preprocessing options in [Vision, Audio & Tensor](vision-audio-tensor.md).
