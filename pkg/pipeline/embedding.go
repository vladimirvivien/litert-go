package pipeline

import (
	"fmt"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type embeddingCfg struct {
	tensor tensorSelector
	l2Norm bool
}

// EmbeddingOption configures Embedding output decoding.
type EmbeddingOption interface {
	applyEmbedding(*embeddingCfg)
}

type embeddingOptFunc func(*embeddingCfg)

func (f embeddingOptFunc) applyEmbedding(c *embeddingCfg) { f(c) }

// L2Normalize scales the decoded embedding vector to unit L2 norm.
func L2Normalize() EmbeddingOption {
	return embeddingOptFunc(func(c *embeddingCfg) { c.l2Norm = true })
}

// Embedding configures decoding of dense feature vectors from f32, u8, or i8
// output tensors with optional unit L2 normalization.
func Embedding(opts ...EmbeddingOption) OutputSpec[[]float32] {
	var cfg embeddingCfg
	for _, o := range opts {
		if o != nil {
			o.applyEmbedding(&cfg)
		}
	}

	return OutputSpec[[]float32]{
		bind: func(bc bindContext) (boundOutput[[]float32], error) {
			sp, idx, err := resolveTensorSpec(bc.sig.outputs, cfg.tensor, "output")
			if err != nil {
				return boundOutput[[]float32]{}, err
			}
			dtype := sp.Type.ElementType
			switch dtype {
			case litert.ElementFloat32, litert.ElementUInt8, litert.ElementInt8:
			default:
				return boundOutput[[]float32]{}, fmt.Errorf("pipeline: %w: unsupported embedding element type %s on %q", litert.ErrInvalidArgument, dtype, sp.Name)
			}

			q := tensor.QuantParams{
				Scale:     sp.Quantization.Scale,
				ZeroPoint: sp.Quantization.ZeroPoint,
			}

			desc := fmt.Sprintf("%s %s", sp.Name, dtype)
			if cfg.l2Norm {
				desc += " l2norm"
			}

			return boundOutput[[]float32]{
				desc: desc,
				read: func(ec *execCtx, _ *runMeta) ([]float32, error) {
					vec, rErr := readFloat32OrDequant(ec.outBufs[idx], dtype, q)
					if rErr != nil {
						return nil, rErr
					}
					if cfg.l2Norm {
						tensor.L2NormalizeInPlace(vec)
					}
					return vec, nil
				},
			}, nil
		},
	}
}
