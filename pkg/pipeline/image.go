package pipeline

import (
	"fmt"
	"image"
	"image/color"
	"math"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

type imageCfg struct {
	tensor       tensorSelector
	resizeMode   vision.ResizeMode
	interp       vision.Interpolation
	channelOrder vision.ChannelOrder
	hasMeanStd   bool
	mean         [3]float32
	std          [3]float32
	hasPadColor  bool
	padColor     color.RGBA
	hasGrayscale bool
	scaler       vision.Scaler
}

// ImageOption configures Image preprocessing.
type ImageOption interface {
	applyImage(*imageCfg)
}

type imageOptFunc func(*imageCfg)

func (f imageOptFunc) applyImage(c *imageCfg) { f(c) }

// Resize selects the aspect-ratio and framing strategy used to match the model's
// expected input width and height.
func Resize(mode vision.ResizeMode) ImageOption {
	return imageOptFunc(func(c *imageCfg) { c.resizeMode = mode })
}

// PadColor sets the border fill color used with vision.ResizeLetterbox.
func PadColor(c color.RGBA) ImageOption {
	return imageOptFunc(func(cfg *imageCfg) {
		cfg.hasPadColor = true
		cfg.padColor = c
	})
}

// Interpolation selects the built-in pixel resampling filter.
func Interpolation(interp vision.Interpolation) ImageOption {
	return imageOptFunc(func(c *imageCfg) { c.interp = interp })
}

// ChannelOrder selects RGB vs BGR channel packing.
func ChannelOrder(order vision.ChannelOrder) ImageOption {
	return imageOptFunc(func(c *imageCfg) { c.channelOrder = order })
}

// MeanStd explicitly overrides per-channel float32 normalization as
// (pixel - mean[c]) / std[c].
func MeanStd(mean, std [3]float32) ImageOption {
	return imageOptFunc(func(c *imageCfg) {
		c.hasMeanStd = true
		c.mean = mean
		c.std = std
	})
}

// Grayscale configures 1-channel Rec.601 luminance output for single-channel models.
func Grayscale() ImageOption {
	return imageOptFunc(func(c *imageCfg) { c.hasGrayscale = true })
}

// Scaler installs a custom high-quality image resizer.
func Scaler(s vision.Scaler) ImageOption {
	return imageOptFunc(func(c *imageCfg) { c.scaler = s })
}

// Image configures an image.Image input stage driven by the model's input tensor
// shape, ElementType, and embedded TFLITE_METADATA normalization parameters.
func Image(opts ...ImageOption) InputSpec[image.Image] {
	var cfg imageCfg
	for _, o := range opts {
		if o != nil {
			o.applyImage(&cfg)
		}
	}

	return InputSpec[image.Image]{
		bind: func(bc bindContext) (boundInput[image.Image], error) {
			sp, idx, err := resolveTensorSpec(bc.sig.inputs, cfg.tensor, "input")
			if err != nil {
				return boundInput[image.Image]{}, err
			}

			w, h, ch, err := parseImageDims(sp.Type.Shape)
			if err != nil {
				return boundInput[image.Image]{}, err
			}
			if ch != 1 && ch != 3 {
				return boundInput[image.Image]{}, fmt.Errorf("pipeline: image tensor %q must have 1 or 3 channels, got %d", sp.Name, ch)
			}
			if cfg.hasGrayscale && ch != 1 {
				return boundInput[image.Image]{}, fmt.Errorf("pipeline: Grayscale() requires 1-channel image tensor, %q has %d", sp.Name, ch)
			}
			grayscale := cfg.hasGrayscale || ch == 1

			dtype := sp.Type.ElementType
			switch dtype {
			case litert.ElementFloat32, litert.ElementUInt8, litert.ElementInt8:
			default:
				return boundInput[image.Image]{}, fmt.Errorf("pipeline: unsupported image tensor element type %s on %q", dtype, sp.Name)
			}

			mean, std, normSrc, err := resolveImageNormalization(cfg, bc.meta, idx, grayscale, dtype)
			if err != nil {
				return boundInput[image.Image]{}, err
			}

			vCfg := vision.Config{
				Width:         w,
				Height:        h,
				ResizeMode:    cfg.resizeMode,
				Interpolation: cfg.interp,
				ChannelOrder:  cfg.channelOrder,
				Mean:          mean,
				Std:           std,
				PadColor:      cfg.padColor,
				Scaler:        cfg.scaler,
				Grayscale:     grayscale,
			}

			colorNote := "RGB"
			if cfg.channelOrder == vision.OrderBGR {
				colorNote = "BGR"
			}
			if grayscale {
				colorNote = "GRAY"
				if hasGrayMeta(bc.meta, idx) {
					colorNote = "GRAY(metadata)"
				}
			}

			desc := fmt.Sprintf("%s %s %dx%dx%d norm=%s", sp.Name, dtype, w, h, ch, normSrc)
			if colorNote != "RGB" {
				desc += " " + colorNote
			}

			return boundInput[image.Image]{
				desc: desc,
				write: func(ec *execCtx, rm *runMeta, img image.Image) error {
					buf := ec.inBufs[idx]
					var (
						lb   vision.LetterboxInfo
						wErr error
					)
					switch dtype {
					case litert.ElementFloat32:
						wErr = buf.viewWriteFloat32(func(dst []float32) error {
							var pErr error
							lb, pErr = vision.PreprocessFloat32Into(dst, img, vCfg)
							return pErr
						})
					case litert.ElementUInt8:
						wErr = buf.viewWriteUint8(func(dst []uint8) error {
							var pErr error
							lb, pErr = vision.PreprocessUint8Into(dst, img, vCfg)
							return pErr
						})
					case litert.ElementInt8:
						wErr = buf.viewWriteInt8(func(dst []int8) error {
							var pErr error
							lb, pErr = vision.PreprocessInt8Into(dst, img, vCfg)
							return pErr
						})
					}
					if wErr != nil {
						return wErr
					}
					if vCfg.ResizeMode == vision.ResizeLetterbox {
						rm.hasLetterbox = true
						rm.letterbox = lb
					}
					return nil
				},
			}, nil
		},
	}
}

func parseImageDims(shape tensor.Shape) (w, h, ch int, err error) {
	switch len(shape) {
	case 4:
		if shape[0] != -1 && shape[0] != 1 {
			return 0, 0, 0, fmt.Errorf("pipeline: image batch dimension must be 1 or dynamic, got %d", shape[0])
		}
		h, w, ch = int(shape[1]), int(shape[2]), int(shape[3])
	case 3:
		h, w, ch = int(shape[0]), int(shape[1]), int(shape[2])
	default:
		return 0, 0, 0, fmt.Errorf("pipeline: expected 3D or 4D NHWC image shape, got %v", shape)
	}
	if h <= 0 || w <= 0 {
		return 0, 0, 0, fmt.Errorf("pipeline: dynamic or non-positive image dimensions %dx%d in shape %v", w, h, shape)
	}
	return w, h, ch, nil
}

func resolveImageNormalization(
	cfg imageCfg,
	meta *litert.ModelMetadata,
	idx int,
	grayscale bool,
	dtype litert.ElementType,
) (mean, std [3]float32, src string, err error) {
	if cfg.hasMeanStd {
		if err = validateMeanStd(cfg.std, grayscale, "explicit MeanStd"); err != nil {
			return [3]float32{}, [3]float32{}, "", err
		}
		return cfg.mean, cfg.std, "explicit", nil
	}
	if dtype != litert.ElementFloat32 {
		return [3]float32{}, [3]float32{}, "quantized", nil
	}
	if meta != nil {
		if norm, ok := meta.InputNormalization(idx); ok {
			mean, std, okNorm, nErr := normStatsToMeanStd(norm, grayscale)
			if nErr != nil {
				return [3]float32{}, [3]float32{}, "", nErr
			}
			if okNorm {
				return mean, std, "metadata", nil
			}
		}
	}
	return [3]float32{}, [3]float32{255, 255, 255}, "default([0,1])", nil
}

func normStatsToMeanStd(norm *litert.NormalizationStats, grayscale bool) (mean, std [3]float32, ok bool, err error) {
	if norm == nil || len(norm.Std) == 0 {
		return [3]float32{}, [3]float32{}, false, nil
	}
	if len(norm.Std) == 1 {
		std = [3]float32{norm.Std[0], norm.Std[0], norm.Std[0]}
	} else {
		if len(norm.Std) < 3 {
			return [3]float32{}, [3]float32{}, false, fmt.Errorf("pipeline: expected 1 or 3 normalization Std values, got %d", len(norm.Std))
		}
		std = [3]float32{norm.Std[0], norm.Std[1], norm.Std[2]}
	}
	switch len(norm.Mean) {
	case 0:
	case 1:
		mean = [3]float32{norm.Mean[0], norm.Mean[0], norm.Mean[0]}
	default:
		if len(norm.Mean) < 3 {
			return [3]float32{}, [3]float32{}, false, fmt.Errorf("pipeline: expected 1 or 3 normalization Mean values, got %d", len(norm.Mean))
		}
		mean = [3]float32{norm.Mean[0], norm.Mean[1], norm.Mean[2]}
	}
	if err = validateMeanStd(std, grayscale, "TFLITE_METADATA Normalization"); err != nil {
		return [3]float32{}, [3]float32{}, false, err
	}
	return mean, std, true, nil
}

func validateMeanStd(std [3]float32, grayscale bool, label string) error {
	check := func(v float32) bool {
		return v == 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)
	}
	if grayscale {
		if check(std[0]) {
			return fmt.Errorf("pipeline: %s Std[0] must be finite and non-zero, got %v", label, std)
		}
		return nil
	}
	if check(std[0]) || check(std[1]) || check(std[2]) {
		return fmt.Errorf("pipeline: %s Std channels must all be finite and non-zero, got %v", label, std)
	}
	return nil
}

func hasGrayMeta(meta *litert.ModelMetadata, idx int) bool {
	if meta == nil || idx < 0 || idx >= len(meta.Inputs) {
		return false
	}
	c := meta.Inputs[idx].Content
	return c != nil && c.Image != nil && c.Image.ColorSpace == litert.ColorSpaceGrayscale
}
