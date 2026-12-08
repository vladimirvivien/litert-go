package pipeline

import (
	"errors"
	"fmt"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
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

// SampleRate sets the target mono sample rate in Hz for PCM resampling,
// overriding TFLITE_METADATA AudioProperties when specified.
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
// resampling, and log-mel spectrogram extraction.
func Audio(opts ...AudioOption) InputSpec[audio.PCM] {
	cfg := buildAudioCfg(opts)
	return InputSpec[audio.PCM]{
		bind: func(bc bindContext) (boundInput[audio.PCM], error) {
			resolved, err := resolveAudioBinding(bc, cfg)
			if err != nil {
				return boundInput[audio.PCM]{}, err
			}
			return boundInput[audio.PCM]{
				desc: resolved.desc,
				write: func(ec *execCtx, _ *runMeta, pcm audio.PCM) error {
					if len(pcm.Samples) == 0 {
						return errors.New("pipeline: empty PCM samples")
					}
					if resolved.targetRate > 0 && pcm.SampleRate <= 0 {
						return fmt.Errorf("pipeline: PCM SampleRate must be positive to resample to %d Hz", resolved.targetRate)
					}
					samples := audio.PreparePCM(pcm, resolved.targetRate)
					if len(samples) == 0 {
						return errors.New("pipeline: prepared PCM is empty")
					}
					return writeAudioFeatures(ec.inBufs[resolved.idx], samples, resolved.mel)
				},
			}, nil
		},
	}
}

// AudioSamples configures a mono float32 sample-slice input stage without
// resampling.
func AudioSamples(opts ...AudioOption) InputSpec[[]float32] {
	cfg := buildAudioCfg(opts)
	return InputSpec[[]float32]{
		bind: func(bc bindContext) (boundInput[[]float32], error) {
			resolved, err := resolveAudioBinding(bc, cfg)
			if err != nil {
				return boundInput[[]float32]{}, err
			}
			return boundInput[[]float32]{
				desc: resolved.desc,
				write: func(ec *execCtx, _ *runMeta, samples []float32) error {
					if len(samples) == 0 {
						return errors.New("pipeline: empty audio samples")
					}
					return writeAudioFeatures(ec.inBufs[resolved.idx], samples, resolved.mel)
				},
			}, nil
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
	idx        int
	targetRate int
	mel        *audio.MelExtractor
	desc       string
}

func resolveAudioBinding(bc bindContext, cfg audioCfg) (resolvedAudio, error) {
	if cfg.sampleRate < 0 {
		return resolvedAudio{}, fmt.Errorf("pipeline: SampleRate must be non-negative, got %d", cfg.sampleRate)
	}
	sp, idx, err := resolveTensorSpec(bc.sig.inputs, cfg.tensor, "input")
	if err != nil {
		return resolvedAudio{}, err
	}
	if sp.Type.ElementType != litert.ElementFloat32 {
		return resolvedAudio{}, fmt.Errorf("pipeline: audio tensor %q must have element type f32, got %s", sp.Name, sp.Type.ElementType)
	}

	var mel *audio.MelExtractor
	melSource := "pcm"
	if cfg.hasMelCfg {
		ext, melErr := audio.NewMelExtractor(cfg.melCfg)
		if melErr != nil {
			return resolvedAudio{}, fmt.Errorf("pipeline: audio MelConfig: %w", melErr)
		}
		mel = ext
		melSource = fmt.Sprintf("mel(%d)", cfg.melCfg.NumMelBins)
	} else if cfg.autoMel && len(sp.Type.Shape) >= 2 {
		last := sp.Type.Shape[len(sp.Type.Shape)-1]
		switch last {
		case 64:
			ext, melErr := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
			if melErr != nil {
				return resolvedAudio{}, melErr
			}
			mel = ext
			melSource = "automel(64)"
		case 80:
			ext, melErr := audio.NewMelExtractor(audio.DefaultWhisperConfig())
			if melErr != nil {
				return resolvedAudio{}, melErr
			}
			mel = ext
			melSource = "automel(80)"
		}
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
	case mel != nil:
		targetRate = mel.Config().SampleRate
		rateSource = "mel"
	}

	desc := fmt.Sprintf("%s f32 rate=%dHz(%s) mode=%s", sp.Name, targetRate, rateSource, melSource)
	return resolvedAudio{
		idx:        idx,
		targetRate: targetRate,
		mel:        mel,
		desc:       desc,
	}, nil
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
	feats := samples
	if mel != nil {
		extracted, frames := mel.Extract(samples)
		if frames == 0 || len(extracted) == 0 {
			return fmt.Errorf("pipeline: audio sample length %d shorter than mel frame length %d",
				len(samples), mel.Config().FrameLength)
		}
		feats = extracted
	}
	return buf.viewWriteFloat32(func(dst []float32) error {
		clear(dst)
		copy(dst, feats)
		return nil
	})
}
