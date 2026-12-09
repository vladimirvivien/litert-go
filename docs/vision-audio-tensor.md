# Vision, Audio & Tensor Helpers

`litert-go` includes three pure-Go helper packages built solely on the Go standard library—`pkg/vision`, `pkg/audio`, and `pkg/tensor`—providing portable computer vision, audio DSP, and vector math primitives directly out of the box.

!!! tip "Automatic wiring with `pkg/pipeline`"

    The high-level [`pkg/pipeline`](pipeline.md) options (`pipeline.Image`, `pipeline.Audio`, `pipeline.Scores`, `pipeline.SSD`, `pipeline.Embedding`) invoke these preprocessing, log-mel spectrogram, NMS, unletterbox, and normalization routines automatically from model metadata. Use `pkg/vision`, `pkg/audio`, and `pkg/tensor` directly for media decoding (`vision.DecodeBytes`, `vision.FromRGB`, `audio.DecodeWAVBytes`), pipeline option types (`vision.ResizeLetterbox`, `audio.MelConfig`), post-pipeline helpers (`vision.CropBox`, `tensor.CosineSimilarity`), or custom `Runner` loops.

---

## Vision Preprocessing and Postprocessing

`pkg/vision` decodes compressed images, converts raw camera buffers, resizes frames, normalizes RGB/BGR tensors, and decodes classification, detection, and segmentation outputs.

### Decoding & Raw Video-Frame Adapters

| Function | Purpose |
|---|---|
| `vision.Decode(r io.Reader)` | Decodes PNG or JPEG streams into `image.Image`. |
| `vision.DecodeBytes(data []byte)` | Decodes PNG or JPEG byte slices into `image.Image`. |
| `vision.FromRGB(data, w, h, stride)` | Copies packed RGB24 video bytes (`stride == 0` defaults to `w * 3`) into `*image.RGBA`. |
| `vision.FromRGBA(data, w, h, stride)` | Copies packed RGBA32 video bytes (`stride == 0` defaults to `w * 4`) into `*image.RGBA`. |
| `vision.FromYCbCr420(y, cb, cr, w, h, yStride, cStride)` | Wraps copied planar YUV 4:2:0 planes into `*image.YCbCr`. |

### Preprocessing Configuration (`vision.Config`)

```go
cfg := vision.Config{
	Width:         224,
	Height:        224,
	ResizeMode:    vision.ResizeLetterbox, // ResizeStretch | ResizeLetterbox | ResizeCenterCrop
	Interpolation: vision.InterpBilinear,  // InterpBilinear | InterpNearest
	ChannelOrder:  vision.OrderRGB,        // OrderRGB | OrderBGR
	Mean:          [3]float32{0, 0, 0},
	Std:           [3]float32{255, 255, 255}, // zero-valued defaults to {255, 255, 255}
	PadColor:      color.RGBA{R: 114, G: 114, B: 114, A: 255},
	Scaler:        nil,   // optional custom vision.Scaler implementation
	Grayscale:     false, // set true for 1-channel Rec.601 luma output
}
```

Pass `img` and `cfg` to the function matching your model's input `ElementType`:

* `vision.PreprocessFloat32(img, cfg)` / `PreprocessFloat32Into(dst, img, cfg)` → NHWC `[]float32` normalized with `(pixel - Mean[c]) / Std[c]`, plus `LetterboxInfo` and `error`.
* `vision.PreprocessUint8(img, cfg)` / `PreprocessUint8Into(dst, img, cfg)` → NHWC `[]uint8` in `[0, 255]`, plus `LetterboxInfo` and `error`.
* `vision.PreprocessInt8(img, cfg)` / `PreprocessInt8Into(dst, img, cfg)` → NHWC `[]int8` centered around `128` (`[-128, 127]`), plus `LetterboxInfo` and `error`.

Plug in any external resampler without changing `litert-go` dependencies by implementing `vision.Scaler`:

```go
type Scaler interface {
	Scale(dst *image.RGBA, src image.Image)
}
```

### Vision Postprocessing

| Function | Purpose |
|---|---|
| `vision.ClassifyTopK(scores, labels, k)` | Returns top-`k` `Classification{Index, Label, Score}` entries sorted by descending score. Falls back to `class_<index>` when `labels` is empty or out of bounds. |
| `vision.DecodeDetections(boxes, classes, scores, numDetections, scoreThreshold)` | Parses `[YMin, XMin, YMax, XMax]` box coordinates, class IDs, and confidence scores above `scoreThreshold` into `[]tensor.Detection`. |
| `vision.UnletterboxBox(box, info)` | Maps normalized `[0, 1]` letterbox coordinates back into `[0, 1]` source-image coordinates. |
| `vision.CropBox(img, box)` | Crops a normalized `[0, 1]` `tensor.Box` region from `img` (using `SubImage` when supported or copying into `*image.RGBA`). |
| `vision.ArgmaxMask(logits, height, width, numClasses)` | Converts flat `[H * W * numClasses]` segmentation logits into a `[H * W]` `[]uint8` class-index mask. |

---

## Audio WAV Decoding & Log-Mel Spectrograms

`pkg/audio` provides stdlib WAV decoding, mono mixing, resampling, and configurable STFT + log-mel feature extraction.

### WAV Decoding & PCM Preparation

* `audio.DecodeWAV(r io.Reader)` and `audio.DecodeWAVBytes(data []byte)` decode RIFF/WAVE streams into normalized `audio.PCM` (`Samples []float32` in `[-1.0, 1.0]`, `SampleRate`, `Channels`). Supports 8/16/24/32-bit integer PCM, 32-bit IEEE float, and `WAVE_FORMAT_EXTENSIBLE`.
* `audio.ToMono(samples, channels)` averages interleaved multi-channel PCM into a mono slice.
* `audio.ResampleLinear(samples, srcRate, dstRate)` linearly resamples mono PCM across sample rates.
* `audio.PreparePCM(p audio.PCM, targetSampleRate int)` combines mono downmixing and resampling in one call (pass `<= 0` to skip resampling).

### Log-Mel Extraction (`MelExtractor`)

Precompute a Hann window and triangular mel filterbank once with `audio.NewMelExtractor(cfg)` and call `ext.Extract(samples)` (or `ext.NumFrames(len(samples))` + `ext.ExtractInto(dst, samples)` for zero-allocation buffer writes) concurrently across goroutines, or invoke `audio.MelSpectrogram(samples, cfg)` for one-off extraction:

```go
ext, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
if err != nil {
	return err
}
features, numFrames := ext.Extract(mono16k)
```

| Field / Preset | Details |
|---|---|
| `DefaultYAMNetConfig()` | `SampleRate: 16000`, `FrameLength: 400`, `HopLength: 160`, `FFTLength: 512`, `NumMelBins: 64`, `MelLowHz: 125`, `MelHighHz: 7500`, `LogFloor: 0.001`, `PeriodicWindow: true` |
| `DefaultWhisperConfig()` | `SampleRate: 16000`, `FrameLength: 400`, `HopLength: 160`, `FFTLength: 512`, `NumMelBins: 80`, `MelLowHz: 0`, `MelHighHz: 8000`, `LogFloor: 1e-10`, `PeriodicWindow: true` |
| `MelConfig.FFTLength` | Must be a power of 2 greater than or equal to `max(2, FrameLength)` (radix-2 FFT). |
| `MelConfig.MelHighHz` | Defaults to `SampleRate / 2.0` (Nyquist frequency) when `<= 0` and must not exceed `SampleRate / 2.0`. |

---

## Tensor Math and Quantization

`pkg/tensor` provides typed N-dimensional tensors (`Tensor[T]`), shape descriptors (`Shape`), IEEE-754 `Float16`/`BFloat16` scalars, affine quantization codecs, classification math, vector scoring, and non-maximum suppression.

### Shapes & `Tensor[T]`

* `tensor.Shape` (`[]int32`) — methods `Rank()`, `IsScalar()`, `IsDynamic()`, `Dim(axis)` (supports negative axes), `NumElements()`, `Strides()`, `ValidateLen(n)`, `Offset(indices...)`, `Equal(other)`, `Match(expected...)` (`-1` wildcard), `Clone()`, and `String()`. Pass to `tensor.CheckDims(v, expected...)` for any `tensor.HasShape`.
* `tensor.Tensor[T]` — pairs row-major `Data []T` with `Shape` (`T` satisfies `tensor.Element`: any `Scalar` or `string`), constructed via `tensor.New(data, dims...)`, `tensor.Zeros[T](dims...)`, or `From1D`/`From2D`/`From3D`/`From4D` with zero-copy `At`, `Set`, `Reshape`, `Slice`, `SliceRange`, and `Clone`. Passing a `tensor.Tensor[T]` into `litert.Inputs` automatically checks or triggers dynamic shape resizing.
* Half-precision types `tensor.Float16` and `tensor.BFloat16` — `FromBits`, `FromFloat32`, `.Bits()`, `.Float32()`, `.IsNaN()`, `.IsInf(sign)`, and batch converters (`Float32ToFloat16[Into]`, `Float16ToFloat32[Into]`, `Float32ToBFloat16[Into]`, `BFloat16ToFloat32[Into]`).

### Quantization (`uint8` and `int8`)

Affine LiteRT quantization maps `real = (quantized - ZeroPoint) * Scale` with round-to-even clamping via `tensor.QuantParams{Scale, ZeroPoint}`:

| Allocating | Pre-Allocated (`Into`) | Purpose |
|---|---|---|
| `QuantizeUint8(src, q)` | `QuantizeUint8Into(dst, src, q)` | Float32 to clamped `uint8` (`[0, 255]`) |
| `DequantizeUint8(src, q)` | `DequantizeUint8Into(dst, src, q)` | `uint8` to `float32` |
| `QuantizeInt8(src, q)` | `QuantizeInt8Into(dst, src, q)` | Float32 to clamped `int8` (`[-128, 127]`) |
| `DequantizeInt8(src, q)` | `DequantizeInt8Into(dst, src, q)` | `int8` to `float32` |

### Logits, Embeddings & Detection Filtering

* `tensor.Softmax(logits)` and `tensor.SoftmaxInPlace(v)` — numerically stable softmax probability normalization.
* `tensor.Argmax(v)` — returns lowest index of maximum value (`-1` if empty).
* `tensor.TopK(v, k)` — returns top-`k` `ScoredIndex{Index, Score}` pairs ordered by descending score, breaking ties by lowest index.
* `tensor.L2Normalize(v)` and `tensor.L2NormalizeInPlace(v)` — unit-L2 normalization (zero-norm vectors stay unchanged).
* `tensor.CosineSimilarity(a, b)` — cosine similarity between equal-length vectors (`float32`).
* `tensor.IoU(a, b Box)` — intersection-over-union for `[YMin, XMin, YMax, XMax]` boxes.
* `tensor.NMS(dets, iouThreshold)` — per-class greedy non-maximum suppression.
* `tensor.NMSClassAgnostic(dets, iouThreshold)` — class-agnostic non-maximum suppression across all labels.
