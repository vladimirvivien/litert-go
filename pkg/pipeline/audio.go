package pipeline

import (
	"fmt"
	"math"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type audioCfg struct {
	tensor     tensorSelector
	sampleRate int
	hasMelCfg  bool
	melCfg     audio.MelConfig
	autoMel    bool
}

// AudioOption configures Audio and AudioSamples input stages.
type AudioOption interface {
	applyAudio(*audioCfg)
}

type audioOptFunc func(*audioCfg)

func (f audioOptFunc) applyAudio(c *audioCfg) { f(c) }

// SampleRate sets the target mono sample rate in Hz for PCM resampling (and
// AutoMel filterbank calibration), overriding TFLITE_METADATA AudioProperties.
func SampleRate(hz int) AudioOption {
	return audioOptFunc(func(c *audioCfg) { c.sampleRate = hz })
}

// MelConfig installs an explicit log-mel spectrogram extractor configuration.
func MelConfig(cfg audio.MelConfig) AudioOption {
	return audioOptFunc(func(c *audioCfg) {
		c.hasMelCfg = true
		c.melCfg = cfg
	})
}

// AutoMel enables log-mel spectrogram extraction automatically when the target
// input tensor has rank >= 2 and ends with 64 (YAMNet) or 80 (Whisper) mel bins.
func AutoMel() AudioOption {
	return audioOptFunc(func(c *audioCfg) { c.autoMel = true })
}

// Audio configures an audio.PCM input stage with optional mono mixdown, linear
// resampling, and log-mel spectrogram extraction. On Engine- and RunnerPool-
// backed pipelines, single-dynamic-axis waveform ([-1], [1, -1]) and mel
// ([-1, M], [1, -1, M]) inputs are resized automatically per run.
func Audio(opts ...AudioOption) InputSpec[audio.PCM] {
	cfg := buildAudioCfg(opts)
	return InputSpec[audio.PCM]{
		bind: func(bc bindContext) (boundInput[audio.PCM], error) {
			resolved, err := resolveAudioBinding(bc, cfg, true)
			if err != nil {
				return boundInput[audio.PCM]{}, err
			}
			prepPCM := func(pcm audio.PCM) ([]float32, error) {
				if len(pcm.Samples) == 0 {
					return nil, fmt.Errorf("pipeline: %w: empty PCM samples", litert.ErrInvalidArgument)
				}
				if resolved.targetRate > 0 && pcm.SampleRate <= 0 {
					return nil, fmt.Errorf("pipeline: %w: PCM SampleRate must be positive to resample to %d Hz", litert.ErrInvalidArgument, resolved.targetRate)
				}
				samples := audio.PreparePCM(pcm, resolved.targetRate)
				if len(samples) == 0 {
					return nil, fmt.Errorf("pipeline: %w: prepared PCM is empty", litert.ErrInvalidArgument)
				}
				return samples, nil
			}

			bi := boundInput[audio.PCM]{
				desc: resolved.desc,
				write: func(ec *execCtx, rm *runMeta, pcm audio.PCM) error {
					var samples []float32
					if rm != nil && rm.prepared != nil {
						samples = rm.prepared.([]float32)
					} else {
						var pErr error
						samples, pErr = prepPCM(pcm)
						if pErr != nil {
							return pErr
						}
					}
					return writeAudioFeatures(ec.inBufs[resolved.idx], samples, resolved.mel)
				},
			}
			if resolved.dynAxis >= 0 {
				bi.dynamicInput = resolved.name
				bi.prepare = func(pcm audio.PCM) (map[string]tensor.Shape, any, error) {
					samples, pErr := prepPCM(pcm)
					if pErr != nil {
						return nil, nil, pErr
					}
					shape, sErr := resolved.inferDynamicShape(samples)
					if sErr != nil {
						return nil, nil, sErr
					}
					return map[string]tensor.Shape{resolved.name: shape}, samples, nil
				}
			}
			return bi, nil
		},
	}
}

// AudioSamples configures a mono float32 sample-slice input stage without
// resampling. On Engine- and RunnerPool-backed pipelines, single-dynamic-axis
// waveform and mel inputs are resized automatically per run.
func AudioSamples(opts ...AudioOption) InputSpec[[]float32] {
	cfg := buildAudioCfg(opts)
	return InputSpec[[]float32]{
		bind: func(bc bindContext) (boundInput[[]float32], error) {
			resolved, err := resolveAudioBinding(bc, cfg, false)
			if err != nil {
				return boundInput[[]float32]{}, err
			}
			bi := boundInput[[]float32]{
				desc: resolved.desc,
				write: func(ec *execCtx, _ *runMeta, samples []float32) error {
					if len(samples) == 0 {
						return fmt.Errorf("pipeline: %w: empty audio samples", litert.ErrInvalidArgument)
					}
					return writeAudioFeatures(ec.inBufs[resolved.idx], samples, resolved.mel)
				},
			}
			if resolved.dynAxis >= 0 {
				bi.dynamicInput = resolved.name
				bi.prepare = func(samples []float32) (map[string]tensor.Shape, any, error) {
					if len(samples) == 0 {
						return nil, nil, fmt.Errorf("pipeline: %w: empty audio samples", litert.ErrInvalidArgument)
					}
					shape, sErr := resolved.inferDynamicShape(samples)
					if sErr != nil {
						return nil, nil, sErr
					}
					return map[string]tensor.Shape{resolved.name: shape}, nil, nil
				}
			}
			return bi, nil
		},
	}
}

func buildAudioCfg(opts []AudioOption) audioCfg {
	var cfg audioCfg
	for _, o := range opts {
		if o != nil {
			o.applyAudio(&cfg)
		}
	}
	return cfg
}

type resolvedAudio struct {
	idx         int
	name        string
	targetRate  int
	mel         *audio.MelExtractor
	dynTemplate tensor.Shape
	dynAxis     int
	dynStride   int
	desc        string
}

func (r resolvedAudio) inferDynamicShape(samples []float32) (tensor.Shape, error) {
	var totalElems int
	if r.mel != nil {
		frames := r.mel.NumFrames(len(samples))
		if frames == 0 {
			return nil, fmt.Errorf("pipeline: %w: audio sample length %d shorter than mel frame length %d",
				litert.ErrInvalidArgument, len(samples), r.mel.Config().FrameLength)
		}
		bins := r.mel.Config().NumMelBins
		if frames > math.MaxInt/bins {
			return nil, fmt.Errorf("pipeline: %w: mel spectrogram size overflows int", litert.ErrInvalidArgument)
		}
		totalElems = frames * bins
	} else {
		totalElems = len(samples)
	}
	if totalElems%r.dynStride != 0 {
		return nil, fmt.Errorf("pipeline: %w: audio feature count %d is not divisible by static shape stride %d for %q (%s)",
			litert.ErrInvalidArgument, totalElems, r.dynStride, r.name, r.dynTemplate.String())
	}
	dynDim := totalElems / r.dynStride
	if dynDim <= 0 || dynDim > math.MaxInt32 {
		return nil, fmt.Errorf("pipeline: %w: inferred dynamic dimension %d out of int32 range for %q",
			litert.ErrInvalidArgument, dynDim, r.name)
	}
	shape := r.dynTemplate.Clone()
	shape[r.dynAxis] = int32(dynDim)
	return shape, nil
}

func resolveAudioBinding(bc bindContext, cfg audioCfg, resamples bool) (resolvedAudio, error) {
	if cfg.sampleRate < 0 {
		return resolvedAudio{}, fmt.Errorf("pipeline: %w: SampleRate must be non-negative, got %d", litert.ErrInvalidArgument, cfg.sampleRate)
	}
	sp, idx, err := resolveTensorSpec(bc.sig.inputs, cfg.tensor, "input")
	if err != nil {
		return resolvedAudio{}, err
	}
	if sp.Type.ElementType != litert.ElementFloat32 {
		return resolvedAudio{}, fmt.Errorf("pipeline: %w: audio tensor %q must have element type f32, got %s", litert.ErrInvalidArgument, sp.Name, sp.Type.ElementType)
	}
	if cfg.hasMelCfg && cfg.sampleRate > 0 && cfg.melCfg.SampleRate > 0 && cfg.melCfg.SampleRate != cfg.sampleRate {
		return resolvedAudio{}, fmt.Errorf("pipeline: %w: SampleRate(%d) conflicts with MelConfig.SampleRate(%d)", litert.ErrInvalidArgument, cfg.sampleRate, cfg.melCfg.SampleRate)
	}

	targetRate := 0
	rateSource := "passthrough"
	switch {
	case cfg.sampleRate > 0:
		targetRate = cfg.sampleRate
		rateSource = "explicit"
	case cfg.hasMelCfg && cfg.melCfg.SampleRate > 0:
		targetRate = cfg.melCfg.SampleRate
		rateSource = "melcfg"
	case metaAudioRate(bc.meta, idx) > 0:
		targetRate = metaAudioRate(bc.meta, idx)
		rateSource = "metadata"
	}

	var mel *audio.MelExtractor
	melSource := "pcm"
	if cfg.hasMelCfg {
		mc := cfg.melCfg
		if mc.SampleRate <= 0 && targetRate > 0 {
			mc.SampleRate = targetRate
		}
		ext, melErr := audio.NewMelExtractor(mc)
		if melErr != nil {
			return resolvedAudio{}, fmt.Errorf("pipeline: %w: audio MelConfig: %v", litert.ErrInvalidArgument, melErr)
		}
		mel = ext
		melSource = fmt.Sprintf("mel(%d)", mc.NumMelBins)
	} else if cfg.autoMel && len(sp.Type.Shape) >= 2 {
		last := sp.Type.Shape[len(sp.Type.Shape)-1]
		var (
			mc    audio.MelConfig
			okMel bool
		)
		switch last {
		case 64:
			mc = audio.DefaultYAMNetConfig()
			melSource = "automel(64)"
			okMel = true
		case 80:
			mc = audio.DefaultWhisperConfig()
			melSource = "automel(80)"
			okMel = true
		}
		if okMel {
			if targetRate > 0 {
				mc.SampleRate = targetRate
				nyquist := float64(targetRate) / 2.0
				if mc.MelHighHz > nyquist {
					mc.MelHighHz = nyquist
				}
			}
			ext, melErr := audio.NewMelExtractor(mc)
			if melErr != nil {
				return resolvedAudio{}, fmt.Errorf("pipeline: %w: AutoMel: %v", litert.ErrInvalidArgument, melErr)
			}
			mel = ext
			if targetRate == 0 {
				targetRate = ext.Config().SampleRate
				rateSource = "mel"
			}
		}
	}

	if !resamples && cfg.sampleRate > 0 && mel == nil {
		return resolvedAudio{}, fmt.Errorf("pipeline: %w: SampleRate(%d) has no effect on AudioSamples without mel extraction; use Audio() to resample PCM", litert.ErrInvalidArgument, cfg.sampleRate)
	}

	dynAxis, dynStride, dynErr := analyzeSingleDynamicAxis(sp.Name, sp.Type.Shape, bc.canResize)
	if dynErr != nil {
		return resolvedAudio{}, dynErr
	}
	if dynAxis >= 0 && mel != nil {
		bins := mel.Config().NumMelBins
		if len(sp.Type.Shape) >= 2 && dynAxis < len(sp.Type.Shape)-1 && int(sp.Type.Shape[len(sp.Type.Shape)-1]) != bins {
			return resolvedAudio{}, fmt.Errorf("pipeline: %w: dynamic mel tensor %q last dim %d does not match NumMelBins %d",
				litert.ErrInvalidArgument, sp.Name, sp.Type.Shape[len(sp.Type.Shape)-1], bins)
		}
	}

	desc := fmt.Sprintf("%s f32 rate=%dHz(%s) mode=%s", sp.Name, targetRate, rateSource, melSource)
	return resolvedAudio{
		idx:         idx,
		name:        sp.Name,
		targetRate:  targetRate,
		mel:         mel,
		dynTemplate: sp.Type.Shape.Clone(),
		dynAxis:     dynAxis,
		dynStride:   dynStride,
		desc:        desc,
	}, nil
}

func analyzeSingleDynamicAxis(name string, shape tensor.Shape, canResize bool) (dynAxis, stride int, err error) {
	if !shape.IsDynamic() {
		return -1, 0, nil
	}
	if !canResize {
		return -1, 0, fmt.Errorf("pipeline: %w: dynamic input %q (%s) requires *litert.Engine or *litert.RunnerPool, or a pre-resized *litert.Runner",
			litert.ErrInvalidArgument, name, shape.String())
	}
	dynAxis = -1
	stride = 1
	for i, d := range shape {
		if d < 0 {
			if dynAxis >= 0 {
				return -1, 0, fmt.Errorf("pipeline: %w: input %q (%s) has multiple dynamic dimensions; specify a concrete shape via WithInputShape",
					litert.ErrInvalidArgument, name, shape.String())
			}
			dynAxis = i
			continue
		}
		if d == 0 {
			return -1, 0, fmt.Errorf("pipeline: %w: dynamic input %q (%s) has zero static dimension", litert.ErrInvalidArgument, name, shape.String())
		}
		if stride > math.MaxInt/int(d) {
			return -1, 0, fmt.Errorf("pipeline: %w: static shape product overflows int for %q (%s)", litert.ErrInvalidArgument, name, shape.String())
		}
		stride *= int(d)
	}
	return dynAxis, stride, nil
}

func metaAudioRate(meta *litert.ModelMetadata, idx int) int {
	if meta == nil || idx < 0 || idx >= len(meta.Inputs) {
		return 0
	}
	c := meta.Inputs[idx].Content
	if c == nil || c.Audio == nil {
		return 0
	}
	return int(c.Audio.SampleRate)
}

func writeAudioFeatures(buf tensorBuf, samples []float32, mel *audio.MelExtractor) error {
	if mel == nil {
		return buf.viewWriteFloat32(func(dst []float32) error {
			clear(dst)
			copy(dst, samples)
			return nil
		})
	}
	frames := mel.NumFrames(len(samples))
	if frames == 0 {
		return fmt.Errorf("pipeline: %w: audio sample length %d shorter than mel frame length %d",
			litert.ErrInvalidArgument, len(samples), mel.Config().FrameLength)
	}
	bins := mel.Config().NumMelBins
	return buf.viewWriteFloat32(func(dst []float32) error {
		if frames <= math.MaxInt/bins && frames*bins <= len(dst) {
			clear(dst[frames*bins:])
			_, err := mel.ExtractInto(dst, samples)
			return err
		}
		extracted, gotFrames := mel.Extract(samples)
		if gotFrames == 0 || len(extracted) == 0 {
			return fmt.Errorf("pipeline: %w: audio sample length %d shorter than mel frame length %d",
				litert.ErrInvalidArgument, len(samples), mel.Config().FrameLength)
		}
		clear(dst)
		copy(dst, extracted)
		return nil
	})
}
