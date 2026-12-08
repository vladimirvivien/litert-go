package pipeline

import (
	"fmt"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// InputBuffers exposes bound model input buffers to custom Input callbacks.
type InputBuffers struct {
	bufs  []tensorBuf
	index map[string]int
	rm    *runMeta
}

// Buffer returns input TensorBuffer i, or nil if out of range or unavailable.
func (b *InputBuffers) Buffer(i int) *litert.TensorBuffer {
	if b == nil || i < 0 || i >= len(b.bufs) {
		return nil
	}
	return b.bufs[i].raw()
}

// BufferByName returns the named input TensorBuffer, or nil if absent.
func (b *InputBuffers) BufferByName(name string) *litert.TensorBuffer {
	if b == nil || b.index == nil {
		return nil
	}
	idx, ok := b.index[name]
	if !ok {
		return nil
	}
	return b.Buffer(idx)
}

// NumBuffers returns the number of bound input tensors.
func (b *InputBuffers) NumBuffers() int {
	if b == nil {
		return 0
	}
	return len(b.bufs)
}

// SetLetterbox records letterbox transform geometry for downstream Output specs
// (such as Result.Letterbox or SSD).
func (b *InputBuffers) SetLetterbox(lb vision.LetterboxInfo) {
	if b == nil || b.rm == nil {
		return
	}
	b.rm.hasLetterbox = true
	b.rm.letterbox = lb
}

// Result exposes bound model output buffers and per-run transform geometry to
// custom Output callbacks.
type Result struct {
	bufs  []tensorBuf
	index map[string]int
	rm    *runMeta
}

// Buffer returns output TensorBuffer i, or nil if out of range or unavailable.
func (r *Result) Buffer(i int) *litert.TensorBuffer {
	if r == nil || i < 0 || i >= len(r.bufs) {
		return nil
	}
	return r.bufs[i].raw()
}

// BufferByName returns the named output TensorBuffer, or nil if absent.
func (r *Result) BufferByName(name string) *litert.TensorBuffer {
	if r == nil || r.index == nil {
		return nil
	}
	idx, ok := r.index[name]
	if !ok {
		return nil
	}
	return r.Buffer(idx)
}

// NumBuffers returns the number of bound output tensors.
func (r *Result) NumBuffers() int {
	if r == nil {
		return 0
	}
	return len(r.bufs)
}

// Letterbox returns the letterbox geometry recorded by the input stage for this
// Run call, if any.
func (r *Result) Letterbox() (vision.LetterboxInfo, bool) {
	if r == nil || r.rm == nil || !r.rm.hasLetterbox {
		return vision.LetterboxInfo{}, false
	}
	return r.rm.letterbox, true
}

// Input constructs a custom InputSpec[In] using caller-supplied fn to populate
// bound input TensorBuffers directly.
func Input[In any](fn func(bufs *InputBuffers, in In) error) InputSpec[In] {
	return InputSpec[In]{
		bind: func(bc bindContext) (boundInput[In], error) {
			if fn == nil {
				return boundInput[In]{}, fmt.Errorf("pipeline: %w: nil custom Input callback", litert.ErrInvalidArgument)
			}
			_ = bc
			return boundInput[In]{
				write: func(ec *execCtx, rm *runMeta, in In) error {
					ib := &InputBuffers{
						bufs:  ec.inBufs,
						index: ec.inIndex,
						rm:    rm,
					}
					return fn(ib, in)
				},
				desc: "custom",
			}, nil
		},
	}
}

// Output constructs a custom OutputSpec[Out] using caller-supplied fn to decode
// bound output TensorBuffers directly.
func Output[Out any](fn func(res *Result) (Out, error)) OutputSpec[Out] {
	return OutputSpec[Out]{
		bind: func(bc bindContext) (boundOutput[Out], error) {
			if fn == nil {
				return boundOutput[Out]{}, fmt.Errorf("pipeline: %w: nil custom Output callback", litert.ErrInvalidArgument)
			}
			_ = bc
			return boundOutput[Out]{
				read: func(ec *execCtx, rm *runMeta) (Out, error) {
					res := &Result{
						bufs:  ec.outBufs,
						index: ec.outIndex,
						rm:    rm,
					}
					return fn(res)
				},
				desc: "custom",
			}, nil
		},
	}
}
