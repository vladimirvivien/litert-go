package litert

import (
	"fmt"
	"slices"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// Inputs maps signature input tensor names to Go input values: typed slices
// ([]float32, []tensor.Float16, []tensor.BFloat16, []string, []byte, ...),
// shaped tensor.Tensor[T] values (whose Shape automatically drives dynamic
// resizing), or caller-managed *TensorBuffer values.
type Inputs map[string]any

type outputEntry struct {
	value      any
	tensorType TensorType
}

// Outputs holds decoded results from Engine.Run or RunnerPool.Run along with the
// exact resolved post-inference shape and ElementType for each output tensor.
type Outputs struct {
	names   []string
	entries map[string]outputEntry
}

func newOutputs(names []string, entries map[string]outputEntry) *Outputs {
	return &Outputs{
		names:   names,
		entries: entries,
	}
}

// Names returns a copy of the output tensor names in signature order.
func (o *Outputs) Names() []string {
	if o == nil {
		return nil
	}
	return slices.Clone(o.names)
}

// Len returns the number of output tensors present in o.
func (o *Outputs) Len() int {
	if o == nil {
		return 0
	}
	return len(o.names)
}

func (o *Outputs) entry(op, name string) (outputEntry, error) {
	if o == nil {
		return outputEntry{}, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "nil Outputs"}
	}
	e, ok := o.entries[name]
	if !ok {
		return outputEntry{}, &Error{Op: op, Sentinel: ErrNotFound, Msg: fmt.Sprintf("output tensor %q not found", name)}
	}
	return e, nil
}

// Shape returns the resolved post-inference shape for named output tensor.
func (o *Outputs) Shape(name string) (tensor.Shape, error) {
	e, err := o.entry("Outputs.Shape", name)
	if err != nil {
		return nil, err
	}
	return e.tensorType.Shape.Clone(), nil
}

// ElementType returns the ElementType for named output tensor.
func (o *Outputs) ElementType(name string) (ElementType, error) {
	e, err := o.entry("Outputs.ElementType", name)
	if err != nil {
		return ElementNone, err
	}
	return e.tensorType.ElementType, nil
}

// Any returns the raw decoded output slice ([]T, []string, or []byte) for name.
func (o *Outputs) Any(name string) (any, error) {
	e, err := o.entry("Outputs.Any", name)
	if err != nil {
		return nil, err
	}
	return e.value, nil
}

// Strings returns the decoded []string slice for ElementString output name.
func (o *Outputs) Strings(name string) ([]string, error) {
	e, err := o.entry("Outputs.Strings", name)
	if err != nil {
		return nil, err
	}
	v, ok := e.value.([]string)
	if !ok {
		return nil, &Error{
			Op:       "Outputs.Strings",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q has value type %T, want []string", name, e.value),
		}
	}
	return v, nil
}

// Bytes returns raw packed bytes for unmapped or raw-byte output name.
func (o *Outputs) Bytes(name string) ([]byte, error) {
	e, err := o.entry("Outputs.Bytes", name)
	if err != nil {
		return nil, err
	}
	v, ok := e.value.([]byte)
	if !ok {
		return nil, &Error{
			Op:       "Outputs.Bytes",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q has value type %T, want []byte", name, e.value),
		}
	}
	return v, nil
}

// OutputSlice extracts typed scalar slice []T for output name.
func OutputSlice[T Element](out *Outputs, name string) ([]T, error) {
	e, err := out.entry("OutputSlice", name)
	if err != nil {
		return nil, err
	}
	v, ok := e.value.([]T)
	if !ok {
		var zero []T
		return nil, &Error{
			Op:       "OutputSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q has value type %T, want %T", name, e.value, zero),
		}
	}
	return v, nil
}

// OutputTensor extracts a shaped tensor.Tensor[T] (supporting both scalar types
// and string) carrying the output's resolved post-inference runtime shape.
func OutputTensor[T tensor.Element](out *Outputs, name string) (tensor.Tensor[T], error) {
	e, err := out.entry("OutputTensor", name)
	if err != nil {
		return tensor.Tensor[T]{}, err
	}
	if e.tensorType.Unranked {
		return tensor.Tensor[T]{}, &Error{
			Op:       "OutputTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q is unranked", name),
		}
	}
	v, ok := e.value.([]T)
	if !ok {
		var zero []T
		return tensor.Tensor[T]{}, &Error{
			Op:       "OutputTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q has value type %T, want %T", name, e.value, zero),
		}
	}
	ten, tErr := tensor.New(v, e.tensorType.Shape...)
	if tErr != nil {
		return tensor.Tensor[T]{}, &Error{
			Op:       "OutputTensor",
			Sentinel: ErrInvalidArgument,
			Cause:    tErr,
		}
	}
	return ten, nil
}

// FirstSlice extracts the sole output tensor from a single-output run as []T.
// Returns ErrInvalidArgument if out has 0 or >1 outputs.
func FirstSlice[T Element](out *Outputs) ([]T, error) {
	if out == nil || len(out.names) != 1 {
		return nil, &Error{
			Op:       "FirstSlice",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("expected single output tensor, got %d", out.Len()),
		}
	}
	return OutputSlice[T](out, out.names[0])
}

// FirstTensor extracts the sole output tensor from a single-output run as a
// shaped tensor.Tensor[T]. Returns ErrInvalidArgument if out has 0 or >1 outputs.
func FirstTensor[T tensor.Element](out *Outputs) (tensor.Tensor[T], error) {
	if out == nil || len(out.names) != 1 {
		return tensor.Tensor[T]{}, &Error{
			Op:       "FirstTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("expected single output tensor, got %d", out.Len()),
		}
	}
	return OutputTensor[T](out, out.names[0])
}
