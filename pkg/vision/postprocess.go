package vision

import (
	"fmt"
	"image"
	"image/draw"
	"math"
	"strconv"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// Classification pairs a predicted class index, display label, and score.
type Classification struct {
	Index int
	Label string
	Score float32
}

// ClassifyTopK selects the top-k highest-scoring predictions and attaches
// labels from labels when in bounds.
func ClassifyTopK(scores []float32, labels []string, k int) []Classification {
	top := tensor.TopK(scores, k)
	if len(top) == 0 {
		return nil
	}
	out := make([]Classification, len(top))
	for i, item := range top {
		var label string
		if item.Index >= 0 && item.Index < len(labels) && labels[item.Index] != "" {
			label = labels[item.Index]
		} else {
			label = "class_" + strconv.Itoa(item.Index)
		}
		out[i] = Classification{
			Index: item.Index,
			Label: label,
			Score: item.Score,
		}
	}
	return out
}

// DecodeDetections parses TFLite object detection output arrays ([YMin, XMin,
// YMax, XMax], class IDs, scores) filtering predictions below scoreThreshold.
func DecodeDetections(boxes, classes, scores []float32, numDetections int, scoreThreshold float32) ([]tensor.Detection, error) {
	if numDetections < 0 {
		return nil, fmt.Errorf("vision: negative numDetections %d", numDetections)
	}
	if numDetections == 0 {
		return nil, nil
	}
	if len(boxes)/4 < numDetections || len(classes) < numDetections || len(scores) < numDetections {
		return nil, fmt.Errorf("vision: detection outputs too short for %d detections (boxes=%d, classes=%d, scores=%d)",
			numDetections, len(boxes), len(classes), len(scores))
	}
	var out []tensor.Detection
	for i := range numDetections {
		if !(scores[i] >= scoreThreshold) {
			continue
		}
		clsVal := float64(classes[i])
		if math.IsNaN(clsVal) || math.IsInf(clsVal, 0) {
			continue
		}
		base := i * 4
		out = append(out, tensor.Detection{
			Box: tensor.Box{
				YMin: boxes[base],
				XMin: boxes[base+1],
				YMax: boxes[base+2],
				XMax: boxes[base+3],
			},
			ClassID: int(math.Round(clsVal)),
			Score:   scores[i],
		})
	}
	return out, nil
}

// UnletterboxBox maps a normalized [0, 1] bounding box from letterboxed input
// coordinates back into normalized [0, 1] source-image coordinates.
func UnletterboxBox(box tensor.Box, info LetterboxInfo) tensor.Box {
	scale := float64(info.Scale)
	if math.IsNaN(scale) || math.IsInf(scale, 0) || scale <= 0 || info.SrcWidth <= 0 || info.SrcHeight <= 0 || info.DstWidth <= 0 || info.DstHeight <= 0 {
		return box
	}
	unscaleX := func(normX float32) float32 {
		px := float64(normX)*float64(info.DstWidth) - float64(info.PadX)
		srcNorm := px / (float64(info.Scale) * float64(info.SrcWidth))
		return clampUnit(srcNorm)
	}
	unscaleY := func(normY float32) float32 {
		px := float64(normY)*float64(info.DstHeight) - float64(info.PadY)
		srcNorm := px / (float64(info.Scale) * float64(info.SrcHeight))
		return clampUnit(srcNorm)
	}
	return tensor.Box{
		YMin: unscaleY(box.YMin),
		XMin: unscaleX(box.XMin),
		YMax: unscaleY(box.YMax),
		XMax: unscaleX(box.XMax),
	}
}

func clampUnit(v float64) float32 {
	if math.IsNaN(v) || v <= 0 {
		return 0
	}
	if v >= 1 {
		return 1
	}
	return float32(v)
}

// CropBox crops the normalized [0, 1] bounding box region from img. Returns nil
// if img is nil/empty, any coordinate is NaN, or the clamped box has zero area.
func CropBox(img image.Image, box tensor.Box) image.Image {
	if img == nil {
		return nil
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil
	}
	if math.IsNaN(float64(box.YMin)) || math.IsNaN(float64(box.XMin)) ||
		math.IsNaN(float64(box.YMax)) || math.IsNaN(float64(box.XMax)) {
		return nil
	}

	yMin := clampUnit(float64(box.YMin))
	xMin := clampUnit(float64(box.XMin))
	yMax := clampUnit(float64(box.YMax))
	xMax := clampUnit(float64(box.XMax))
	if yMax <= yMin || xMax <= xMin {
		return nil
	}

	x0 := b.Min.X + int(math.Floor(float64(xMin)*float64(w)))
	y0 := b.Min.Y + int(math.Floor(float64(yMin)*float64(h)))
	x1 := b.Min.X + int(math.Ceil(float64(xMax)*float64(w)))
	y1 := b.Min.Y + int(math.Ceil(float64(yMax)*float64(h)))
	if x1 <= x0 || y1 <= y0 {
		return nil
	}

	rect := image.Rectangle{Min: image.Point{X: x0, Y: y0}, Max: image.Point{X: x1, Y: y1}}.Intersect(b)
	if rect.Empty() {
		return nil
	}

	type subImager interface {
		SubImage(r image.Rectangle) image.Image
	}
	if si, ok := img.(subImager); ok {
		return si.SubImage(rect)
	}

	out := image.NewRGBA(image.Rect(0, 0, rect.Dx(), rect.Dy()))
	draw.Draw(out, out.Bounds(), img, rect.Min, draw.Src)
	return out
}

// ArgmaxMask converts dense per-pixel segmentation logits [H * W * numClasses]
// into a flat [H * W] class-index mask.
func ArgmaxMask(logits []float32, height, width, numClasses int) ([]uint8, error) {
	if height <= 0 || width <= 0 || numClasses <= 0 || numClasses > 256 {
		return nil, fmt.Errorf("vision: invalid segmentation mask dimensions (%dx%d, classes=%d)", height, width, numClasses)
	}
	if height > math.MaxInt/width {
		return nil, fmt.Errorf("vision: segmentation mask dimensions %dx%d overflow int", height, width)
	}
	pixels := height * width
	if pixels > math.MaxInt/numClasses {
		return nil, fmt.Errorf("vision: segmentation logits size (%d*%d) overflows int", pixels, numClasses)
	}
	if len(logits) != pixels*numClasses {
		return nil, fmt.Errorf("vision: logits length %d != %d*%d*%d", len(logits), height, width, numClasses)
	}
	mask := make([]uint8, pixels)
	for i := range pixels {
		off := i * numClasses
		mask[i] = uint8(tensor.Argmax(logits[off : off+numClasses]))
	}
	return mask, nil
}
