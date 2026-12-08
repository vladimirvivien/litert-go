package pipeline

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// Detection extends tensor.Detection with its resolved human-readable Label.
type Detection struct {
	tensor.Detection
	Label string
}

type ssdCfg struct {
	threshold     float32
	hasThreshold  bool
	nmsIOU        float32
	classAgnostic bool
	noNMS         bool
	hasIndices    bool
	boxesIdx      int
	classesIdx    int
	scoresIdx     int
	countIdx      int
	labels        []string
	labelsFile    string
}

// SSDOption configures SSD object detection decoding.
type SSDOption interface {
	applySSD(*ssdCfg)
}

type ssdOptFunc func(*ssdCfg)

func (f ssdOptFunc) applySSD(c *ssdCfg) { f(c) }

// Threshold sets the minimum confidence score, overriding TFLITE_METADATA
// ScoreThresholding.
func Threshold(score float32) SSDOption {
	return ssdOptFunc(func(c *ssdCfg) {
		c.threshold = score
		c.hasThreshold = true
	})
}

// NMS configures per-class non-maximum suppression with the given IoU threshold.
func NMS(iou float32) SSDOption {
	return ssdOptFunc(func(c *ssdCfg) {
		c.nmsIOU = iou
		c.classAgnostic = false
		c.noNMS = false
	})
}

// ClassAgnosticNMS configures class-agnostic non-maximum suppression.
func ClassAgnosticNMS(iou float32) SSDOption {
	return ssdOptFunc(func(c *ssdCfg) {
		c.nmsIOU = iou
		c.classAgnostic = true
		c.noNMS = false
	})
}

// NoNMS disables non-maximum suppression in SSD decoding.
func NoNMS() SSDOption {
	return ssdOptFunc(func(c *ssdCfg) { c.noNMS = true })
}

// OutputIndices explicitly specifies output tensor indices for
// boxes, classes, scores, and optional count (pass count < 0 for 3-output models).
func OutputIndices(boxes, classes, scores, count int) SSDOption {
	return ssdOptFunc(func(c *ssdCfg) {
		c.hasIndices = true
		c.boxesIdx = boxes
		c.classesIdx = classes
		c.scoresIdx = scores
		c.countIdx = count
	})
}

// SSD configures decoding of 3- or 4-output TFLite SSD detection models,
// applying BoundingBoxProperties remapping, NMS, automatic unletterboxing when
// paired with Image(Resize(vision.ResizeLetterbox)), and label lookup.
func SSD(opts ...SSDOption) OutputSpec[[]Detection] {
	cfg := ssdCfg{nmsIOU: 0.5}
	for _, o := range opts {
		if o != nil {
			o.applySSD(&cfg)
		}
	}

	return OutputSpec[[]Detection]{
		bind: func(bc bindContext) (boundOutput[[]Detection], error) {
			if !cfg.noNMS && (math.IsNaN(float64(cfg.nmsIOU)) || cfg.nmsIOU <= 0 || cfg.nmsIOU > 1) {
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: NMS IoU threshold must be in (0, 1], got %v", cfg.nmsIOU)
			}
			if cfg.hasThreshold && math.IsNaN(float64(cfg.threshold)) {
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: Threshold must not be NaN")
			}

			outSpecs := bc.sig.outputs
			if len(outSpecs) < 3 {
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: SSD expects >= 3 output tensors, got %d", len(outSpecs))
			}

			boxesIdx, classesIdx, scoresIdx, countIdx, err := resolveSSDIndices(cfg, outSpecs, bc.meta)
			if err != nil {
				return boundOutput[[]Detection]{}, err
			}

			labels, labelSrc, err := resolveLabels(cfg.labels, cfg.labelsFile, bc.meta, classesIdx)
			if err != nil {
				return boundOutput[[]Detection]{}, err
			}

			thresh := float32(0.5)
			threshSrc := "default"
			switch {
			case cfg.hasThreshold:
				thresh = cfg.threshold
				threshSrc = "explicit"
			case bc.meta != nil && scoresIdx < len(bc.meta.Outputs) && bc.meta.Outputs[scoresIdx].ScoreThresholding != nil:
				thresh = bc.meta.Outputs[scoresIdx].ScoreThresholding.GlobalThreshold
				threshSrc = "metadata"
			}

			bbProps := resolveBBProps(bc.meta, boxesIdx)
			inW, inH := firstImageDims(bc.sig.inputs)

			desc := fmt.Sprintf("boxes=%s classes=%s scores=%s thresh=%.3g(%s) labels=%s",
				outSpecs[boxesIdx].Name, outSpecs[classesIdx].Name, outSpecs[scoresIdx].Name,
				thresh, threshSrc, labelSrc)
			if countIdx >= 0 {
				desc += " count=" + outSpecs[countIdx].Name
			}

			return boundOutput[[]Detection]{
				desc: desc,
				read: func(ec *execCtx, rm *runMeta) ([]Detection, error) {
					rawDets, dErr := decodeSSDOutputs(
						ec.outBufs, boxesIdx, classesIdx, scoresIdx, countIdx,
						thresh, bbProps, rm, inW, inH,
					)
					if dErr != nil {
						return nil, dErr
					}
					if !cfg.noNMS {
						if cfg.classAgnostic {
							rawDets = tensor.NMSClassAgnostic(rawDets, cfg.nmsIOU)
						} else {
							rawDets = tensor.NMS(rawDets, cfg.nmsIOU)
						}
					}
					out := make([]Detection, len(rawDets))
					for i, d := range rawDets {
						if rm != nil && rm.hasLetterbox {
							d.Box = vision.UnletterboxBox(d.Box, rm.letterbox)
						}
						out[i] = Detection{
							Detection: d,
							Label:     lookupLabel(labels, d.ClassID),
						}
					}
					return out, nil
				},
			}, nil
		},
	}
}

func resolveSSDIndices(cfg ssdCfg, outSpecs []litert.TensorSpec, meta *litert.ModelMetadata) (boxes, classes, scores, count int, err error) {
	n := len(outSpecs)
	if cfg.hasIndices {
		boxes, classes, scores, count = cfg.boxesIdx, cfg.classesIdx, cfg.scoresIdx, cfg.countIdx
		if boxes < 0 || boxes >= n || classes < 0 || classes >= n || scores < 0 || scores >= n {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: SSD output index out of range [0, %d)", n)
		}
		if count >= n {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: SSD count output index %d out of range [0, %d)", count, n)
		}
		seen := map[int]bool{boxes: true, classes: true, scores: true}
		if len(seen) != 3 || (count >= 0 && seen[count]) {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: duplicate SSD output indices (%d, %d, %d, %d)", boxes, classes, scores, count)
		}
		if err = checkSSDFloat32(outSpecs, boxes, classes, scores, count); err != nil {
			return 0, 0, 0, -1, err
		}
		return boxes, classes, scores, count, nil
	}

	boxes, classes, scores, count = 0, 1, 2, -1
	if n >= 4 {
		count = 3
	}
	if !ssdDefaultMatches(outSpecs) {
		if ib, ic, is, ik, ok := inferReorderedSSD(outSpecs, meta); ok {
			boxes, classes, scores, count = ib, ic, is, ik
		}
	}
	if err = checkSSDFloat32(outSpecs, boxes, classes, scores, count); err != nil {
		return 0, 0, 0, -1, err
	}
	return boxes, classes, scores, count, nil
}

func ssdDefaultMatches(outSpecs []litert.TensorSpec) bool {
	if !lastDimIs(outSpecs[0], 4) {
		return false
	}
	if len(outSpecs) >= 4 && !isCountTensor(outSpecs[3]) {
		return false
	}
	return true
}

func inferReorderedSSD(outSpecs []litert.TensorSpec, meta *litert.ModelMetadata) (boxes, classes, scores, count int, ok bool) {
	n := len(outSpecs)
	boxes, classes, scores, count = -1, -1, -1, -1

	if meta != nil {
		for i := range min(n, len(meta.Outputs)) {
			om := meta.Outputs[i]
			if boxes < 0 && om.Content != nil && om.Content.Type == litert.ContentBoundingBox && lastDimIs(outSpecs[i], 4) {
				boxes = i
			}
			if scores < 0 && om.ScoreThresholding != nil && !lastDimIs(outSpecs[i], 4) {
				scores = i
			}
			if classes < 0 && len(om.AssociatedFiles) > 0 {
				classes = i
			}
		}
	}

	if boxes < 0 {
		for i, sp := range outSpecs {
			if lastDimIs(sp, 4) {
				boxes = i
				break
			}
		}
	}
	if boxes < 0 {
		return 0, 0, 0, -1, false
	}

	if n >= 4 {
		for i, sp := range outSpecs {
			if i == boxes {
				continue
			}
			if isCountTensor(sp) || strings.Contains(strings.ToLower(sp.Name), "count") || strings.Contains(strings.ToLower(sp.Name), "num") {
				count = i
				break
			}
		}
	}

	for i, sp := range outSpecs {
		if i == boxes || i == count || i == scores || i == classes {
			continue
		}
		lower := strings.ToLower(sp.Name)
		switch {
		case scores < 0 && (strings.Contains(lower, "score") || strings.Contains(lower, "prob")):
			scores = i
		case classes < 0 && (strings.Contains(lower, "class") || strings.Contains(lower, "cat")):
			classes = i
		}
	}

	var rem []int
	for i := range outSpecs {
		if i != boxes && i != count && i != classes && i != scores {
			rem = append(rem, i)
		}
	}
	if classes < 0 && len(rem) > 0 {
		classes = rem[0]
		rem = rem[1:]
	}
	if scores < 0 && len(rem) > 0 {
		scores = rem[0]
	}
	if classes < 0 || scores < 0 {
		return 0, 0, 0, -1, false
	}
	return boxes, classes, scores, count, true
}

func checkSSDFloat32(specs []litert.TensorSpec, boxes, classes, scores, count int) error {
	idxs := []int{boxes, classes, scores}
	if count >= 0 {
		idxs = append(idxs, count)
	}
	for _, i := range idxs {
		if specs[i].Type.ElementType != litert.ElementFloat32 {
			return fmt.Errorf("pipeline: SSD output tensor %q must have element type f32, got %s",
				specs[i].Name, specs[i].Type.ElementType)
		}
	}
	return nil
}

func lastDimIs(sp litert.TensorSpec, want int32) bool {
	sh := sp.Type.Shape
	return len(sh) >= 2 && sh[len(sh)-1] == want
}

func isCountTensor(sp litert.TensorSpec) bool {
	elems, ok := sp.Type.NumElements()
	return ok && elems == 1
}

type bbDecodeCfg struct {
	hasMeta   bool
	idx       [4]int
	boxType   litert.BoundingBoxType
	coordType litert.CoordinateType
}

func resolveBBProps(meta *litert.ModelMetadata, boxesIdx int) bbDecodeCfg {
	if meta == nil || boxesIdx < 0 || boxesIdx >= len(meta.Outputs) {
		return bbDecodeCfg{}
	}
	cp := meta.Outputs[boxesIdx].Content
	if cp == nil || cp.BoundingBox == nil {
		return bbDecodeCfg{}
	}
	bb := cp.BoundingBox
	order := [4]int{0, 1, 2, 3}
	if len(bb.Index) == 4 {
		valid := true
		for i, v := range bb.Index {
			if v > 3 {
				valid = false
				break
			}
			order[i] = int(v)
		}
		if !valid {
			order = [4]int{0, 1, 2, 3}
		}
	}
	return bbDecodeCfg{
		hasMeta:   true,
		idx:       order,
		boxType:   bb.Type,
		coordType: bb.CoordinateType,
	}
}

func firstImageDims(specs []litert.TensorSpec) (w, h int) {
	if len(specs) == 0 {
		return 0, 0
	}
	pw, ph, _, err := parseImageDims(specs[0].Type.Shape)
	if err != nil {
		return 0, 0
	}
	return pw, ph
}

func decodeSSDOutputs(
	outBufs []tensorBuf,
	boxesIdx, classesIdx, scoresIdx, countIdx int,
	threshold float32,
	bb bbDecodeCfg,
	rm *runMeta,
	inW, inH int,
) ([]tensor.Detection, error) {
	var boxes, classes, scores []float32
	var numDet int
	var hasCount bool

	if err := outBufs[boxesIdx].viewReadFloat32(func(src []float32) error {
		boxes = slices.Clone(src)
		return nil
	}); err != nil {
		return nil, err
	}
	if err := outBufs[classesIdx].viewReadFloat32(func(src []float32) error {
		classes = slices.Clone(src)
		return nil
	}); err != nil {
		return nil, err
	}
	if err := outBufs[scoresIdx].viewReadFloat32(func(src []float32) error {
		scores = slices.Clone(src)
		return nil
	}); err != nil {
		return nil, err
	}

	numDet = len(scores)
	if countIdx >= 0 && countIdx < len(outBufs) {
		if err := outBufs[countIdx].viewReadFloat32(func(src []float32) error {
			if len(src) > 0 {
				numDet = int(src[0])
				hasCount = true
			}
			return nil
		}); err != nil {
			return nil, err
		}
	}
	if hasCount && numDet < 0 {
		return nil, fmt.Errorf("pipeline: negative SSD numDetections %d", numDet)
	}
	if numDet > len(scores) {
		numDet = len(scores)
	}
	if numDet == 0 {
		return nil, nil
	}
	if len(boxes) < numDet*4 || len(classes) < numDet {
		return nil, fmt.Errorf("pipeline: SSD outputs too short for %d detections (boxes=%d, classes=%d, scores=%d)",
			numDet, len(boxes), len(classes), len(scores))
	}

	if !bb.hasMeta {
		return vision.DecodeDetections(boxes, classes, scores, numDet, threshold)
	}

	pxW, pxH := inW, inH
	if rm != nil && rm.hasLetterbox && rm.letterbox.DstWidth > 0 && rm.letterbox.DstHeight > 0 {
		pxW, pxH = rm.letterbox.DstWidth, rm.letterbox.DstHeight
	}

	var out []tensor.Detection
	for i := range numDet {
		if scores[i] < threshold {
			continue
		}
		base := i * 4
		v0 := boxes[base+bb.idx[0]]
		v1 := boxes[base+bb.idx[1]]
		v2 := boxes[base+bb.idx[2]]
		v3 := boxes[base+bb.idx[3]]

		var box tensor.Box
		switch bb.boxType {
		case litert.BoundingBoxUpperLeft:
			box = tensor.Box{XMin: v0, YMin: v1, XMax: v0 + v2, YMax: v1 + v3}
		case litert.BoundingBoxCenter:
			hw, hh := v2*0.5, v3*0.5
			box = tensor.Box{XMin: v0 - hw, YMin: v1 - hh, XMax: v0 + hw, YMax: v1 + hh}
		default:
			box = tensor.Box{XMin: v0, YMin: v1, XMax: v2, YMax: v3}
		}

		if bb.coordType == litert.CoordinatePixel && pxW > 0 && pxH > 0 {
			fw, fh := float32(pxW), float32(pxH)
			box.XMin /= fw
			box.XMax /= fw
			box.YMin /= fh
			box.YMax /= fh
		}

		out = append(out, tensor.Detection{
			Box:     box,
			ClassID: int(classes[i]),
			Score:   scores[i],
		})
	}
	return out, nil
}

func lookupLabel(labels []string, classID int) string {
	if classID >= 0 && classID < len(labels) && labels[classID] != "" {
		return labels[classID]
	}
	return fmt.Sprintf("class_%d", classID)
}
