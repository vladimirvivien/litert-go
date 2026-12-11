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
// boxes, classes, scores, and optional count (pass count < 0 for 3-output
// models, or classes < 0 and count < 0 for 2-output MediaPipe anchor models).
func OutputIndices(boxes, classes, scores, count int) SSDOption {
	return ssdOptFunc(func(c *ssdCfg) {
		c.hasIndices = true
		c.boxesIdx = boxes
		c.classesIdx = classes
		c.scoresIdx = scores
		c.countIdx = count
	})
}

// SSD configures decoding of 2-output MediaPipe anchor-based SSD models (with
// embedded DETECTOR_METADATA) as well as 3- or 4-output TFLite SSD detection
// models, applying BoundingBoxProperties remapping, NMS, automatic
// unletterboxing when paired with Image(Resize(vision.ResizeLetterbox)), and
// label lookup.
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
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: NMS IoU threshold must be in (0, 1], got %v", litert.ErrInvalidArgument, cfg.nmsIOU)
			}
			if cfg.hasThreshold && math.IsNaN(float64(cfg.threshold)) {
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: Threshold must not be NaN", litert.ErrInvalidArgument)
			}

			outSpecs := bc.sig.outputs
			if len(outSpecs) == 2 {
				return bindTwoOutputSSD(cfg, bc)
			}
			if len(outSpecs) < 2 {
				return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: SSD expects 2, 3, or 4 output tensors, got %d", litert.ErrInvalidArgument, len(outSpecs))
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
			case bc.meta != nil && scoresIdx < len(bc.meta.Outputs) && bc.meta.Outputs[scoresIdx].ScoreThresholding != nil && !math.IsNaN(float64(bc.meta.Outputs[scoresIdx].ScoreThresholding.GlobalThreshold)):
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
			return 0, 0, 0, -1, fmt.Errorf("pipeline: %w: SSD output index out of range [0, %d)", litert.ErrInvalidArgument, n)
		}
		if count >= n {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: %w: SSD count output index %d out of range [0, %d)", litert.ErrInvalidArgument, count, n)
		}
		seen := map[int]bool{boxes: true, classes: true, scores: true}
		if len(seen) != 3 || (count >= 0 && seen[count]) {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: %w: duplicate SSD output indices (%d, %d, %d, %d)", litert.ErrInvalidArgument, boxes, classes, scores, count)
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
		ib, ic, is, ik, ok := inferReorderedSSD(outSpecs, meta)
		if !ok {
			return 0, 0, 0, -1, fmt.Errorf("pipeline: %w: could not infer SSD output tensor layout; specify OutputIndices(boxes, classes, scores, count) explicitly", litert.ErrInvalidArgument)
		}
		boxes, classes, scores, count = ib, ic, is, ik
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

func hasLabelAssocFile(files []litert.AssociatedFile) bool {
	for _, af := range files {
		if af.Type == "TENSOR_AXIS_LABELS" || af.Type == "TENSOR_VALUE_LABELS" {
			return true
		}
	}
	return false
}

func inferReorderedSSD(outSpecs []litert.TensorSpec, meta *litert.ModelMetadata) (boxes, classes, scores, count int, ok bool) {
	n := len(outSpecs)
	boxes, classes, scores, count = -1, -1, -1, -1

	if meta != nil {
		for i := range min(n, len(meta.Outputs)) {
			om := meta.Outputs[i]
			switch {
			case boxes < 0 && om.Content != nil && om.Content.Type == litert.ContentBoundingBox && canBeBoxesShape(outSpecs[i]):
				boxes = i
			case scores < 0 && om.ScoreThresholding != nil && !lastDimIs(outSpecs[i], 4):
				scores = i
			case classes < 0 && hasLabelAssocFile(om.AssociatedFiles) && !lastDimIs(outSpecs[i], 4):
				classes = i
			}
		}
	}

	if boxes < 0 {
		for i, sp := range outSpecs {
			if i == scores || i == classes {
				continue
			}
			if lastDimIs(sp, 4) {
				boxes = i
				break
			}
		}
	}
	if boxes < 0 {
		for i, sp := range outSpecs {
			if i == scores || i == classes || !canBeBoxesShape(sp) {
				continue
			}
			if hasSSDNameKeyword(sp, meta, i, "box", "loc") {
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
			if i == boxes || i == scores || i == classes {
				continue
			}
			if hasSSDNameKeyword(sp, meta, i, "count", "num") {
				count = i
				break
			}
		}
		if count < 0 {
			emptyCount := 0
			for i, sp := range outSpecs {
				if i == boxes || i == scores || i == classes {
					continue
				}
				if !sp.Type.Unranked && len(sp.Type.Shape) == 0 {
					emptyCount++
				}
			}
			for i, sp := range outSpecs {
				if i == boxes || i == scores || i == classes {
					continue
				}
				if isDistinguishingCountTensor(sp, emptyCount == 1) {
					count = i
					break
				}
			}
		}
	}

	for i, sp := range outSpecs {
		if i == boxes || i == count || i == scores || i == classes {
			continue
		}
		switch {
		case scores < 0 && hasSSDNameKeyword(sp, meta, i, "score", "prob"):
			scores = i
		case classes < 0 && hasSSDNameKeyword(sp, meta, i, "class", "cat"):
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
		rem = rem[1:]
	}
	if n >= 4 && count < 0 && len(rem) > 0 && isCountTensor(outSpecs[rem[0]]) {
		count = rem[0]
	}
	if classes < 0 || scores < 0 {
		return 0, 0, 0, -1, false
	}
	return boxes, classes, scores, count, true
}

func hasSSDNameKeyword(sp litert.TensorSpec, meta *litert.ModelMetadata, idx int, words ...string) bool {
	gLower := strings.ToLower(sp.Name)
	var mLower string
	if meta != nil && idx >= 0 && idx < len(meta.Outputs) {
		mLower = strings.ToLower(meta.Outputs[idx].Name)
	}
	for _, w := range words {
		if strings.Contains(gLower, w) || (mLower != "" && strings.Contains(mLower, w)) {
			return true
		}
	}
	return false
}

func canBeBoxesShape(sp litert.TensorSpec) bool {
	if sp.Type.Unranked || len(sp.Type.Shape) == 0 {
		return true
	}
	sh := sp.Type.Shape
	last := sh[len(sh)-1]
	return last == 4 || last < 0
}

func isDistinguishingCountTensor(sp litert.TensorSpec, allowEmptyScalar bool) bool {
	sh := sp.Type.Shape
	if len(sh) == 0 {
		return !sp.Type.Unranked && allowEmptyScalar
	}
	return isCountTensor(sp)
}

func checkSSDFloat32(specs []litert.TensorSpec, boxes, classes, scores, count int) error {
	idxs := []int{boxes, classes, scores}
	if count >= 0 {
		idxs = append(idxs, count)
	}
	for _, i := range idxs {
		if specs[i].Type.ElementType != litert.ElementFloat32 {
			return fmt.Errorf("pipeline: %w: SSD output tensor %q must have element type f32, got %s",
				litert.ErrInvalidArgument, specs[i].Name, specs[i].Type.ElementType)
		}
	}
	return nil
}

func lastDimIs(sp litert.TensorSpec, want int32) bool {
	sh := sp.Type.Shape
	return len(sh) >= 2 && sh[len(sh)-1] == want
}

func isCountTensor(sp litert.TensorSpec) bool {
	sh := sp.Type.Shape
	if len(sh) == 1 && sh[0] == -1 {
		return true
	}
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
	pw, ph, _, _, err := parseImageDims(specs[0].Type.Shape)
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
		var rawCount float32
		if err := outBufs[countIdx].viewReadFloat32(func(src []float32) error {
			if len(src) > 0 {
				rawCount = src[0]
				hasCount = true
			}
			return nil
		}); err != nil {
			return nil, err
		}
		if hasCount {
			fCount := float64(rawCount)
			if math.IsNaN(fCount) || math.IsInf(fCount, 0) || fCount < 0 {
				return nil, fmt.Errorf("pipeline: %w: invalid SSD numDetections %v", litert.ErrInvalidArgument, rawCount)
			}
			if fCount >= float64(len(scores)) {
				numDet = len(scores)
			} else {
				numDet = int(math.Round(fCount))
			}
		}
	}
	if numDet > len(scores) {
		numDet = len(scores)
	}
	if numDet == 0 {
		return nil, nil
	}
	if len(boxes)/4 < numDet || len(classes) < numDet {
		return nil, fmt.Errorf("pipeline: %w: SSD outputs too short for %d detections (boxes=%d, classes=%d, scores=%d)",
			litert.ErrInvalidArgument, numDet, len(boxes), len(classes), len(scores))
	}

	if !bb.hasMeta {
		return vision.DecodeDetections(boxes, classes, scores, numDet, threshold)
	}

	pxW, pxH := inW, inH
	if rm != nil && rm.dstW > 0 && rm.dstH > 0 {
		pxW, pxH = rm.dstW, rm.dstH
	} else if rm != nil && rm.hasLetterbox && rm.letterbox.DstWidth > 0 && rm.letterbox.DstHeight > 0 {
		pxW, pxH = rm.letterbox.DstWidth, rm.letterbox.DstHeight
	}

	var out []tensor.Detection
	for i := range numDet {
		if !(scores[i] >= threshold) {
			continue
		}
		clsVal := float64(classes[i])
		if math.IsNaN(clsVal) || math.IsInf(clsVal, 0) {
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
			ClassID: int(math.Round(clsVal)),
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

func bindTwoOutputSSD(cfg ssdCfg, bc bindContext) (boundOutput[[]Detection], error) {
	if bc.meta == nil || bc.meta.Detector == nil || bc.meta.Detector.Decoding == nil || len(bc.meta.Detector.Anchors) == 0 {
		return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: 2-output SSD model requires embedded DETECTOR_METADATA anchors and decoding options", litert.ErrInvalidArgument)
	}
	det := bc.meta.Detector
	dec := det.Decoding
	if dec.NumBoxes <= 0 || dec.NumClasses <= 0 || dec.NumCoords < 4 {
		return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: invalid DETECTOR_METADATA decoding dims (boxes=%d, classes=%d, coords=%d)",
			litert.ErrInvalidArgument, dec.NumBoxes, dec.NumClasses, dec.NumCoords)
	}
	if int64(dec.NumBoxes) > math.MaxInt/int64(dec.NumClasses) || int64(dec.NumBoxes) > math.MaxInt/int64(dec.NumCoords) {
		return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: DETECTOR_METADATA tensor size overflow (boxes=%d, classes=%d, coords=%d)",
			litert.ErrInvalidArgument, dec.NumBoxes, dec.NumClasses, dec.NumCoords)
	}
	if len(det.Anchors) < int(dec.NumBoxes) {
		return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: DETECTOR_METADATA has %d anchors, need at least %d",
			litert.ErrInvalidArgument, len(det.Anchors), dec.NumBoxes)
	}
	for _, sc := range []struct {
		name string
		val  float32
	}{
		{"x_scale", dec.XScale},
		{"y_scale", dec.YScale},
		{"w_scale", dec.WScale},
		{"h_scale", dec.HScale},
	} {
		f := float64(sc.val)
		if math.IsNaN(f) || math.IsInf(f, 0) || f <= 0 {
			return boundOutput[[]Detection]{}, fmt.Errorf("pipeline: %w: invalid DETECTOR_METADATA %s=%v",
				litert.ErrInvalidArgument, sc.name, sc.val)
		}
	}

	outSpecs := bc.sig.outputs
	boxesIdx, scoresIdx, err := resolveTwoOutputSSDIndices(cfg, outSpecs, bc.meta, dec)
	if err != nil {
		return boundOutput[[]Detection]{}, err
	}

	labels, labelSrc, err := resolveLabels(cfg.labels, cfg.labelsFile, bc.meta, scoresIdx)
	if err != nil {
		return boundOutput[[]Detection]{}, err
	}

	skipBackground := len(labels) > 0 && strings.EqualFold(strings.TrimSpace(labels[0]), "background")

	thresh := float32(0.5)
	threshSrc := "default"
	switch {
	case cfg.hasThreshold:
		thresh = cfg.threshold
		threshSrc = "explicit"
	case scoresIdx < len(bc.meta.Outputs) && bc.meta.Outputs[scoresIdx].ScoreThresholding != nil && !math.IsNaN(float64(bc.meta.Outputs[scoresIdx].ScoreThresholding.GlobalThreshold)):
		thresh = bc.meta.Outputs[scoresIdx].ScoreThresholding.GlobalThreshold
		threshSrc = "metadata"
	}

	anchors := slices.Clone(det.Anchors[:dec.NumBoxes])
	decCopy := *dec

	desc := fmt.Sprintf("boxes=%s scores=%s anchors=%d thresh=%.3g(%s) labels=%s",
		outSpecs[boxesIdx].Name, outSpecs[scoresIdx].Name, decCopy.NumBoxes,
		thresh, threshSrc, labelSrc)

	return boundOutput[[]Detection]{
		desc: desc,
		read: func(ec *execCtx, rm *runMeta) ([]Detection, error) {
			rawDets, dErr := decodeAnchorSSDOutputs(
				ec.outBufs, boxesIdx, scoresIdx,
				anchors, decCopy, thresh, skipBackground,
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
}

func resolveTwoOutputSSDIndices(cfg ssdCfg, outSpecs []litert.TensorSpec, meta *litert.ModelMetadata, dec *litert.TensorsDecodingOptions) (boxesIdx, scoresIdx int, err error) {
	if cfg.hasIndices {
		if cfg.classesIdx >= 0 || cfg.countIdx >= 0 {
			return 0, 0, fmt.Errorf("pipeline: %w: 2-output SSD requires classes < 0 and count < 0 in OutputIndices", litert.ErrInvalidArgument)
		}
		if cfg.boxesIdx < 0 || cfg.boxesIdx >= 2 || cfg.scoresIdx < 0 || cfg.scoresIdx >= 2 || cfg.boxesIdx == cfg.scoresIdx {
			return 0, 0, fmt.Errorf("pipeline: %w: invalid 2-output SSD indices (boxes=%d, scores=%d)", litert.ErrInvalidArgument, cfg.boxesIdx, cfg.scoresIdx)
		}
		boxesIdx, scoresIdx = cfg.boxesIdx, cfg.scoresIdx
	} else {
		boxesIdx, scoresIdx = -1, -1
		if meta != nil {
			for i := range min(2, len(meta.Outputs)) {
				om := meta.Outputs[i]
				switch {
				case boxesIdx < 0 && om.Content != nil && om.Content.Type == litert.ContentBoundingBox:
					boxesIdx = i
				case scoresIdx < 0 && (hasLabelAssocFile(om.AssociatedFiles) || om.ScoreThresholding != nil):
					scoresIdx = i
				}
			}
		}
		if boxesIdx < 0 {
			for i, sp := range outSpecs {
				if i != scoresIdx && matchesAnchorTensorShape(sp.Type.Shape, dec.NumBoxes, dec.NumCoords) {
					boxesIdx = i
					break
				}
			}
		}
		if scoresIdx < 0 {
			for i, sp := range outSpecs {
				if i != boxesIdx && matchesAnchorTensorShape(sp.Type.Shape, dec.NumBoxes, dec.NumClasses) {
					scoresIdx = i
					break
				}
			}
		}
		if boxesIdx < 0 && scoresIdx >= 0 {
			boxesIdx = 1 - scoresIdx
		} else if scoresIdx < 0 && boxesIdx >= 0 {
			scoresIdx = 1 - boxesIdx
		}
		if boxesIdx < 0 || scoresIdx < 0 {
			for i, sp := range outSpecs {
				switch {
				case boxesIdx < 0 && hasSSDNameKeyword(sp, meta, i, "box", "loc"):
					boxesIdx = i
				case scoresIdx < 0 && hasSSDNameKeyword(sp, meta, i, "score", "prob"):
					scoresIdx = i
				}
			}
		}
		if boxesIdx < 0 && scoresIdx >= 0 {
			boxesIdx = 1 - scoresIdx
		} else if scoresIdx < 0 && boxesIdx >= 0 {
			scoresIdx = 1 - boxesIdx
		}
		if boxesIdx < 0 || scoresIdx < 0 || boxesIdx == scoresIdx {
			return 0, 0, fmt.Errorf("pipeline: %w: could not infer 2-output SSD tensor layout; specify OutputIndices(boxes, -1, scores, -1) explicitly", litert.ErrInvalidArgument)
		}
	}

	for _, idx := range []int{boxesIdx, scoresIdx} {
		if outSpecs[idx].Type.ElementType != litert.ElementFloat32 {
			return 0, 0, fmt.Errorf("pipeline: %w: SSD output tensor %q must have element type f32, got %s",
				litert.ErrInvalidArgument, outSpecs[idx].Name, outSpecs[idx].Type.ElementType)
		}
	}
	if !matchesAnchorTensorShape(outSpecs[boxesIdx].Type.Shape, dec.NumBoxes, dec.NumCoords) {
		return 0, 0, fmt.Errorf("pipeline: %w: SSD boxes tensor %q shape %s does not match [%d, %d]",
			litert.ErrInvalidArgument, outSpecs[boxesIdx].Name, outSpecs[boxesIdx].Type.Shape.String(), dec.NumBoxes, dec.NumCoords)
	}
	if !matchesAnchorTensorShape(outSpecs[scoresIdx].Type.Shape, dec.NumBoxes, dec.NumClasses) {
		return 0, 0, fmt.Errorf("pipeline: %w: SSD scores tensor %q shape %s does not match [%d, %d]",
			litert.ErrInvalidArgument, outSpecs[scoresIdx].Name, outSpecs[scoresIdx].Type.Shape.String(), dec.NumBoxes, dec.NumClasses)
	}
	return boxesIdx, scoresIdx, nil
}

// matchesAnchorTensorShape accepts [1, N, D], [1, 1, N, D], [N, D], or
// dynamic/unranked placeholder shapes whose concrete trailing dimensions match.
func matchesAnchorTensorShape(sh tensor.Shape, wantBoxes, wantLast int32) bool {
	if len(sh) == 0 {
		return true
	}
	if len(sh) < 2 || len(sh) > 4 {
		return false
	}
	for _, d := range sh[:len(sh)-2] {
		if d > 0 && d != 1 {
			return false
		}
	}
	nDim := sh[len(sh)-2]
	dDim := sh[len(sh)-1]
	if nDim > 0 && nDim != wantBoxes {
		return false
	}
	if dDim > 0 && dDim != wantLast {
		return false
	}
	return true
}

type anchorHit struct {
	anchorIdx int
	classID   int
	score     float32
}

func decodeAnchorSSDOutputs(
	outBufs []tensorBuf,
	boxesIdx, scoresIdx int,
	anchors []litert.FixedAnchor,
	dec litert.TensorsDecodingOptions,
	threshold float32,
	skipBackground bool,
) ([]tensor.Detection, error) {
	numBoxes := int(dec.NumBoxes)
	numClasses := int(dec.NumClasses)
	numCoords := int(dec.NumCoords)

	startClass := 0
	if skipBackground {
		startClass = 1
	}
	if startClass >= numClasses {
		return nil, nil
	}

	useRawPreFilter := dec.SigmoidScore && threshold > 0 && threshold < 1
	var rawThresh float32
	if useRawPreFilter {
		rawThresh = float32(math.Log(float64(threshold) / (1.0 - float64(threshold))))
	}

	var hits []anchorHit
	if err := outBufs[scoresIdx].viewReadFloat32(func(rawScores []float32) error {
		need := numBoxes * numClasses
		if len(rawScores) < need {
			return fmt.Errorf("pipeline: %w: SSD scores buffer too short (got %d, need %d)",
				litert.ErrInvalidArgument, len(rawScores), need)
		}
		for i := range numBoxes {
			row := rawScores[i*numClasses : (i+1)*numClasses]
			bestClass := -1
			var bestVal float32
			for c := startClass; c < numClasses; c++ {
				v := row[c]
				if math.IsNaN(float64(v)) {
					continue
				}
				if bestClass < 0 || v > bestVal {
					bestVal = v
					bestClass = c
				}
			}
			if bestClass < 0 {
				continue
			}
			score := bestVal
			if dec.SigmoidScore {
				if threshold > 1 {
					continue
				}
				if useRawPreFilter && bestVal < rawThresh-1e-6 {
					continue
				}
				score = float32(1.0 / (1.0 + math.Exp(-float64(bestVal))))
			}
			if score >= threshold {
				hits = append(hits, anchorHit{
					anchorIdx: i,
					classID:   bestClass,
					score:     score,
				})
			}
		}
		return nil
	}); err != nil {
		return nil, err
	}

	if len(hits) == 0 {
		return nil, nil
	}

	xScale := float64(dec.XScale)
	yScale := float64(dec.YScale)
	wScale := float64(dec.WScale)
	hScale := float64(dec.HScale)

	var out []tensor.Detection
	if err := outBufs[boxesIdx].viewReadFloat32(func(rawBoxes []float32) error {
		need := numBoxes * numCoords
		if len(rawBoxes) < need {
			return fmt.Errorf("pipeline: %w: SSD boxes buffer too short (got %d, need %d)",
				litert.ErrInvalidArgument, len(rawBoxes), need)
		}
		out = make([]tensor.Detection, 0, len(hits))
		for _, h := range hits {
			base := h.anchorIdx * numCoords
			rawY := float64(rawBoxes[base])
			rawX := float64(rawBoxes[base+1])
			rawH := float64(rawBoxes[base+2])
			rawW := float64(rawBoxes[base+3])
			if math.IsNaN(rawY) || math.IsNaN(rawX) || math.IsNaN(rawH) || math.IsNaN(rawW) ||
				math.IsInf(rawY, 0) || math.IsInf(rawX, 0) || math.IsInf(rawH, 0) || math.IsInf(rawW, 0) {
				continue
			}

			a := anchors[h.anchorIdx]
			aW := float64(a.Width)
			aH := float64(a.Height)
			xCenter := rawX/xScale*aW + float64(a.XCenter)
			yCenter := rawY/yScale*aH + float64(a.YCenter)

			var bh, bw float64
			if dec.ApplyExponentialOnBoxSize {
				bh = math.Exp(rawH/hScale) * aH
				bw = math.Exp(rawW/wScale) * aW
			} else {
				bh = rawH / hScale * aH
				bw = rawW / wScale * aW
			}
			if math.IsNaN(bh) || math.IsNaN(bw) || math.IsInf(bh, 0) || math.IsInf(bw, 0) ||
				math.IsNaN(xCenter) || math.IsNaN(yCenter) || math.IsInf(xCenter, 0) || math.IsInf(yCenter, 0) {
				continue
			}

			out = append(out, tensor.Detection{
				Box: tensor.Box{
					YMin: float32(yCenter - bh*0.5),
					XMin: float32(xCenter - bw*0.5),
					YMax: float32(yCenter + bh*0.5),
					XMax: float32(xCenter + bw*0.5),
				},
				ClassID: h.classID,
				Score:   h.score,
			})
		}
		return nil
	}); err != nil {
		return nil, err
	}
	return out, nil
}
