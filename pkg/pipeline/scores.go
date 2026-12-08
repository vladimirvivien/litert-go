package pipeline

import (
	"fmt"
	"math"
	"slices"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// ScoreMode controls how raw classification outputs are turned into probabilities.
// ScoreAuto, ScoreSoftmax, and ScoreRaw all satisfy ScoreOption directly.
type ScoreMode int

const (
	// ScoreAuto preserves values that are already calibrated probabilities and
	// applies softmax to logits.
	ScoreAuto ScoreMode = iota
	// ScoreSoftmax always applies softmax across the score vector.
	ScoreSoftmax
	// ScoreRaw passes raw or dequantized scores directly without softmax.
	ScoreRaw
)

// String returns the human-readable name for m.
func (m ScoreMode) String() string {
	switch m {
	case ScoreAuto:
		return "auto"
	case ScoreSoftmax:
		return "softmax"
	case ScoreRaw:
		return "raw"
	default:
		return fmt.Sprintf("ScoreMode(%d)", m)
	}
}

func (m ScoreMode) applyScore(c *scoreCfg) { c.mode = m }

type scoreCfg struct {
	tensor      tensorSelector
	topK        int
	hasTopK     bool
	mode        ScoreMode
	minScore    float32
	hasMinScore bool
	labels      []string
	labelsFile  string
}

// ScoreOption configures Scores output decoding.
type ScoreOption interface {
	applyScore(*scoreCfg)
}

type scoreOptFunc func(*scoreCfg)

func (f scoreOptFunc) applyScore(c *scoreCfg) { f(c) }

// TopK limits the returned classifications to at most k highest-scoring entries.
func TopK(k int) ScoreOption {
	return scoreOptFunc(func(c *scoreCfg) {
		c.topK = k
		c.hasTopK = true
	})
}

// MinScore filters classifications below threshold, overriding any embedded
// TFLITE_METADATA ScoreThresholding value.
func MinScore(threshold float32) ScoreOption {
	return scoreOptFunc(func(c *scoreCfg) {
		c.minScore = threshold
		c.hasMinScore = true
	})
}

// Scores configures classification decoding into top-K vision.Classification
// entries with label resolution and optional softmax / score thresholding.
func Scores(opts ...ScoreOption) OutputSpec[[]vision.Classification] {
	cfg := scoreCfg{topK: 5}
	for _, o := range opts {
		if o != nil {
			o.applyScore(&cfg)
		}
	}

	return OutputSpec[[]vision.Classification]{
		bind: func(bc bindContext) (boundOutput[[]vision.Classification], error) {
			if cfg.hasTopK && cfg.topK <= 0 {
				return boundOutput[[]vision.Classification]{}, fmt.Errorf("pipeline: %w: TopK must be positive, got %d", litert.ErrInvalidArgument, cfg.topK)
			}
			if cfg.mode != ScoreAuto && cfg.mode != ScoreSoftmax && cfg.mode != ScoreRaw {
				return boundOutput[[]vision.Classification]{}, fmt.Errorf("pipeline: %w: invalid ScoreMode %d", litert.ErrInvalidArgument, cfg.mode)
			}
			if cfg.hasMinScore && math.IsNaN(float64(cfg.minScore)) {
				return boundOutput[[]vision.Classification]{}, fmt.Errorf("pipeline: %w: MinScore must not be NaN", litert.ErrInvalidArgument)
			}

			sp, idx, err := resolveTensorSpec(bc.sig.outputs, cfg.tensor, "output")
			if err != nil {
				return boundOutput[[]vision.Classification]{}, err
			}

			dtype := sp.Type.ElementType
			switch dtype {
			case litert.ElementFloat32, litert.ElementUInt8, litert.ElementInt8:
			default:
				return boundOutput[[]vision.Classification]{}, fmt.Errorf("pipeline: %w: unsupported score tensor element type %s on %q", litert.ErrInvalidArgument, dtype, sp.Name)
			}

			labels, labelSrc, err := resolveLabels(cfg.labels, cfg.labelsFile, bc.meta, idx)
			if err != nil {
				return boundOutput[[]vision.Classification]{}, err
			}

			hasThresh := cfg.hasMinScore
			thresh := cfg.minScore
			threshSrc := "explicit"
			if !hasThresh && bc.meta != nil && idx < len(bc.meta.Outputs) && bc.meta.Outputs[idx].ScoreThresholding != nil {
				metaThresh := bc.meta.Outputs[idx].ScoreThresholding.GlobalThreshold
				if !math.IsNaN(float64(metaThresh)) {
					hasThresh = true
					thresh = metaThresh
					threshSrc = "metadata"
				}
			}

			q := tensor.QuantParams{
				Scale:     sp.Quantization.Scale,
				ZeroPoint: sp.Quantization.ZeroPoint,
			}

			desc := fmt.Sprintf("%s %s topK=%d mode=%s labels=%s", sp.Name, dtype, cfg.topK, cfg.mode, labelSrc)
			if hasThresh {
				desc += fmt.Sprintf(" min=%.3g(%s)", thresh, threshSrc)
			}

			return boundOutput[[]vision.Classification]{
				desc: desc,
				read: func(ec *execCtx, _ *runMeta) ([]vision.Classification, error) {
					scores, rErr := readScoresSlice(ec.outBufs[idx], dtype, q, cfg.mode)
					if rErr != nil {
						return nil, rErr
					}
					cls := vision.ClassifyTopK(scores, labels, cfg.topK)
					if hasThresh && len(cls) > 0 {
						cls = slices.DeleteFunc(cls, func(c vision.Classification) bool {
							return !(c.Score >= thresh)
						})
					}
					return cls, nil
				},
			}, nil
		},
	}
}

func readScoresSlice(buf tensorBuf, dtype litert.ElementType, q tensor.QuantParams, mode ScoreMode) ([]float32, error) {
	scores, err := readFloat32OrDequant(buf, dtype, q)
	if err != nil {
		return nil, err
	}
	switch dtype {
	case litert.ElementUInt8:
		if mode == ScoreSoftmax || (mode == ScoreAuto && !allInUnitRange(scores)) {
			tensor.SoftmaxInPlace(scores)
		}
	default:
		if mode == ScoreSoftmax || (mode == ScoreAuto && !isProbDistribution(scores)) {
			tensor.SoftmaxInPlace(scores)
		}
	}
	return scores, nil
}

func isProbDistribution(s []float32) bool {
	if len(s) == 0 {
		return false
	}
	if len(s) == 1 {
		v := float64(s[0])
		return !math.IsNaN(v) && v >= -1e-3 && v <= 1.001
	}
	var sum float64
	for _, x := range s {
		v := float64(x)
		if math.IsNaN(v) || math.IsInf(v, 0) || v < -1e-3 || v > 1.001 {
			return false
		}
		sum += v
	}
	return sum >= 0.95 && sum <= 1.05
}

func allInUnitRange(s []float32) bool {
	if len(s) == 0 {
		return false
	}
	for _, x := range s {
		v := float64(x)
		if math.IsNaN(v) || math.IsInf(v, 0) || v < -1e-3 || v > 1.001 {
			return false
		}
	}
	return true
}
