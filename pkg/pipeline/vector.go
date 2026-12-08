package pipeline

import (
	"fmt"
	"math"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type vectorCfg struct {
	tensor tensorSelector
}

// VectorOption configures Vector inputs.
type VectorOption interface {
	applyVector(*vectorCfg)
}

// Vector configures a typed 1D or flat scalar slice input stage matching
// element type T at Pipeline construction time. On Engine- and RunnerPool-
// backed pipelines, single-dynamic-axis shapes (such as [-1] or [1, -1]) are
// resized automatically from len(in) on each Run call.
func Vector[T litert.Element](opts ...VectorOption) InputSpec[[]T] {
	var cfg vectorCfg
	for _, o := range opts {
		if o != nil {
			o.applyVector(&cfg)
		}
	}

	return InputSpec[[]T]{
		bind: func(bc bindContext) (boundInput[[]T], error) {
			sp, idx, err := resolveTensorSpec(bc.sig.inputs, cfg.tensor, "input")
			if err != nil {
				return boundInput[[]T]{}, err
			}
			want := elementTypeOf[T]()
			if sp.Type.ElementType != want {
				return boundInput[[]T]{}, fmt.Errorf("pipeline: %w: Vector[%s] cannot bind input tensor %q of type %s",
					litert.ErrInvalidArgument, want, sp.Name, sp.Type.ElementType)
			}

			dynAxis, dynStride, dynErr := analyzeSingleDynamicAxis(sp.Name, sp.Type.Shape, bc.canResize)
			if dynErr != nil {
				return boundInput[[]T]{}, dynErr
			}
			wantElems, hasStaticElems := sp.Type.NumElements()
			dynTemplate := sp.Type.Shape.Clone()

			bi := boundInput[[]T]{
				desc: fmt.Sprintf("%s %s", sp.Name, sp.Type.String()),
				write: func(ec *execCtx, _ *runMeta, in []T) error {
					if hasStaticElems && len(in) != wantElems {
						return fmt.Errorf("pipeline: %w: input %q expects %d elements, got %d", litert.ErrInvalidArgument, sp.Name, wantElems, len(in))
					}
					return ec.inBufs[idx].writeAny(in)
				},
			}
			if dynAxis >= 0 {
				bi.dynamicInput = sp.Name
				bi.prepare = func(in []T) (map[string]tensor.Shape, any, error) {
					if len(in) == 0 || len(in)%dynStride != 0 {
						return nil, nil, fmt.Errorf("pipeline: %w: input %q length %d must be a positive multiple of %d for shape %s",
							litert.ErrInvalidArgument, sp.Name, len(in), dynStride, dynTemplate.String())
					}
					dynDim := len(in) / dynStride
					if dynDim > math.MaxInt32 {
						return nil, nil, fmt.Errorf("pipeline: %w: inferred dimension %d overflows int32 for %q",
							litert.ErrInvalidArgument, dynDim, sp.Name)
					}
					shape := dynTemplate.Clone()
					shape[dynAxis] = int32(dynDim)
					return map[string]tensor.Shape{sp.Name: shape}, nil, nil
				}
			}
			return bi, nil
		},
	}
}

func elementTypeOf[T litert.Element]() litert.ElementType {
	switch any((*T)(nil)).(type) {
	case *float32:
		return litert.ElementFloat32
	case *float64:
		return litert.ElementFloat64
	case *tensor.Float16:
		return litert.ElementFloat16
	case *tensor.BFloat16:
		return litert.ElementBFloat16
	case *int8:
		return litert.ElementInt8
	case *uint8:
		return litert.ElementUInt8
	case *int16:
		return litert.ElementInt16
	case *uint16:
		return litert.ElementUInt16
	case *int32:
		return litert.ElementInt32
	case *uint32:
		return litert.ElementUInt32
	case *int64:
		return litert.ElementInt64
	case *uint64:
		return litert.ElementUInt64
	case *bool:
		return litert.ElementBool
	default:
		return litert.ElementNone
	}
}
