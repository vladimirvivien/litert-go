package pipeline

import (
	"fmt"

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
// element type T at Pipeline construction time.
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
				return boundInput[[]T]{}, fmt.Errorf("pipeline: Vector[%s] cannot bind input tensor %q of type %s",
					want, sp.Name, sp.Type.ElementType)
			}
			wantElems, hasStaticElems := sp.Type.NumElements()

			return boundInput[[]T]{
				desc: fmt.Sprintf("%s %s", sp.Name, sp.Type.String()),
				write: func(ec *execCtx, _ *runMeta, in []T) error {
					if hasStaticElems && len(in) != wantElems {
						return fmt.Errorf("pipeline: input %q expects %d elements, got %d", sp.Name, wantElems, len(in))
					}
					return ec.inBufs[idx].writeAny(in)
				},
			}, nil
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
