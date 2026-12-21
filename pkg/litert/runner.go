package litert

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync/atomic"
	"unsafe"
)

// Runner binds a CompiledModel signature to a fixed set of input and output
// TensorBuffers and pins all FFI argument slots once at construction so repeated
// synchronous calls run with zero heap allocations.
type Runner struct {
	cm         *CompiledModel
	model      *Model
	sig        *Signature
	slot       *poolSlot
	inBufs     []*TensorBuffer
	outBufs    []*TensorBuffer
	inIndex    map[string]int
	outIndex   map[string]int
	ownedBufs  bool
	inHandles  []uintptr
	outHandles []uintptr
	asyncFlag  byte

	syncArgs      [6]uintptr
	asyncArgs     [7]uintptr
	syncOptsArgs  [7]uintptr
	asyncOptsArgs [8]uintptr

	pin       runtime.Pinner
	usedAsync bool
	closed    atomic.Bool
}

// NewRunner creates a Runner binding cm signature sig to inputs and outputs.
// Callers retain ownership of inputs and outputs unless constructed through
// Engine.NewRunner.
func NewRunner(cm *CompiledModel, sig int, inputs, outputs []*TensorBuffer) (*Runner, error) {
	if !cm.valid() {
		return nil, ErrClosed
	}
	if sig < 0 {
		return nil, &Error{Op: "NewRunner", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("negative signature %d", sig)}
	}
	for _, b := range inputs {
		if !b.valid() {
			return nil, ErrClosed
		}
	}
	for _, b := range outputs {
		if !b.valid() {
			return nil, ErrClosed
		}
	}

	r := &Runner{
		cm:      cm,
		model:   cm.model,
		inBufs:  append([]*TensorBuffer(nil), inputs...),
		outBufs: append([]*TensorBuffer(nil), outputs...),
	}
	if sigObj, sErr := cm.signatureAt("NewRunner", sig); sErr == nil && sigObj != nil {
		r.sig = resolveSignatureFromBuffers(sigObj, inputs, outputs)
		if len(inputs) == len(sigObj.inputs) && len(outputs) == len(sigObj.outputs) {
			r.setTensorNames(specNames(sigObj.inputs), specNames(sigObj.outputs))
		}
	}

	var inAddr, outAddr uintptr
	if len(inputs) > 0 {
		r.inHandles = make([]uintptr, len(inputs))
		for i, b := range inputs {
			r.inHandles[i] = b.handle
		}
		r.pin.Pin(&r.inHandles[0])
		inAddr = uintptr(unsafe.Pointer(&r.inHandles[0]))
	}
	if len(outputs) > 0 {
		r.outHandles = make([]uintptr, len(outputs))
		for i, b := range outputs {
			r.outHandles[i] = b.handle
		}
		r.pin.Pin(&r.outHandles[0])
		outAddr = uintptr(unsafe.Pointer(&r.outHandles[0]))
	}

	r.pin.Pin(&r.asyncFlag)
	asyncAddr := uintptr(unsafe.Pointer(&r.asyncFlag))

	r.syncArgs = [6]uintptr{
		cm.handle,
		uintptr(sig),
		uintptr(len(inputs)),
		inAddr,
		uintptr(len(outputs)),
		outAddr,
	}
	r.asyncArgs = [7]uintptr{
		cm.handle,
		uintptr(sig),
		uintptr(len(inputs)),
		inAddr,
		uintptr(len(outputs)),
		outAddr,
		asyncAddr,
	}
	r.syncOptsArgs = [7]uintptr{
		cm.handle,
		uintptr(sig),
		uintptr(len(inputs)),
		inAddr,
		uintptr(len(outputs)),
		outAddr,
		0,
	}
	r.asyncOptsArgs = [8]uintptr{
		cm.handle,
		uintptr(sig),
		uintptr(len(inputs)),
		inAddr,
		uintptr(len(outputs)),
		outAddr,
		asyncAddr,
		0,
	}
	trackHandle(r)
	return r, nil
}

func (r *Runner) prepareSyncRun(op string, ctx context.Context, opts *Options, withOpts bool) (uintptr, func(), error) {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return 0, nil, ErrClosed
	}
	for _, b := range r.inBufs {
		if !b.valid() {
			return 0, nil, ErrClosed
		}
	}
	for _, b := range r.outBufs {
		if !b.valid() {
			return 0, nil, ErrClosed
		}
	}
	var optHandle uintptr
	if withOpts && opts != nil {
		if !opts.valid() {
			return 0, nil, ErrClosed
		}
		optHandle = opts.handle
	}
	cleanup, err := r.cm.armCancel(op, ctx)
	if err != nil {
		return 0, nil, err
	}
	if r.usedAsync {
		for _, b := range r.outBufs {
			if clearErr := b.ClearEvent(); clearErr != nil {
				if cleanup != nil {
					cleanup()
				}
				return 0, nil, clearErr
			}
		}
		r.usedAsync = false
	}
	return optHandle, cleanup, nil
}

func (r *Runner) prepareAsyncRun(op string, ctx context.Context, opts *Options, withOpts bool) (uintptr, func(), error) {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return 0, nil, ErrClosed
	}
	for _, b := range r.inBufs {
		if !b.valid() {
			return 0, nil, ErrClosed
		}
	}
	for _, b := range r.outBufs {
		if !b.valid() {
			return 0, nil, ErrClosed
		}
	}
	var optHandle uintptr
	if withOpts && opts != nil {
		if !opts.valid() {
			return 0, nil, ErrClosed
		}
		optHandle = opts.handle
	}
	cleanup, err := r.cm.armCancel(op, ctx)
	if err != nil {
		return 0, nil, err
	}
	for _, b := range r.outBufs {
		if clearErr := b.ClearEvent(); clearErr != nil {
			if cleanup != nil {
				cleanup()
			}
			return 0, nil, clearErr
		}
	}
	r.asyncFlag = 0
	return optHandle, cleanup, nil
}

// Run executes the bound signature synchronously using pre-pinned slots.
func (r *Runner) Run(ctx context.Context) error {
	_, cleanup, err := r.prepareSyncRun("Runner.Run", ctx, nil, false)
	if err != nil {
		return err
	}
	if cleanup != nil {
		defer cleanup()
	}
	st, callErr := r.cm.syms.RunCompiledModel.CallStatusSyscall(r.syncArgs[:])
	return statusErrCtx(ctx, "LiteRtRunCompiledModel", st, callErr)
}

// RunWithOptions executes the bound signature synchronously with per-run
// LiteRtOptions (or nil for default options) and zero steady-state allocations.
func (r *Runner) RunWithOptions(ctx context.Context, opts *Options) error {
	optHandle, cleanup, err := r.prepareSyncRun("Runner.RunWithOptions", ctx, opts, true)
	if err != nil {
		return err
	}
	if cleanup != nil {
		defer cleanup()
	}
	r.syncOptsArgs[6] = optHandle
	st, callErr := r.cm.syms.RunCompiledModelWithOptions.CallStatusSyscall(r.syncOptsArgs[:])
	runtime.KeepAlive(opts)
	return statusErrCtx(ctx, "LiteRtRunCompiledModelWithOptions", st, callErr)
}

// RunAsync executes the bound signature asynchronously when supported by the
// backend, clearing stale output events from prior asynchronous runs first.
func (r *Runner) RunAsync(ctx context.Context) (bool, error) {
	_, cleanup, err := r.prepareAsyncRun("Runner.RunAsync", ctx, nil, false)
	if err != nil {
		return false, err
	}
	if cleanup != nil {
		defer cleanup()
	}
	st, callErr := r.cm.syms.RunCompiledModelAsync.CallStatusSyscall(r.asyncArgs[:])
	if err := statusErrCtx(ctx, "LiteRtRunCompiledModelAsync", st, callErr); err != nil {
		return false, err
	}
	r.usedAsync = r.asyncFlag != 0
	return r.usedAsync, nil
}

// RunAsyncWithOptions executes the bound signature asynchronously with per-run
// LiteRtOptions (or nil for default options).
func (r *Runner) RunAsyncWithOptions(ctx context.Context, opts *Options) (bool, error) {
	optHandle, cleanup, err := r.prepareAsyncRun("Runner.RunAsyncWithOptions", ctx, opts, true)
	if err != nil {
		return false, err
	}
	if cleanup != nil {
		defer cleanup()
	}
	r.asyncOptsArgs[7] = optHandle
	st, callErr := r.cm.syms.RunCompiledModelAsyncWithOptions.CallStatusSyscall(r.asyncOptsArgs[:])
	runtime.KeepAlive(opts)
	if err := statusErrCtx(ctx, "LiteRtRunCompiledModelAsyncWithOptions", st, callErr); err != nil {
		return false, err
	}
	r.usedAsync = r.asyncFlag != 0
	return r.usedAsync, nil
}

// Input returns bound input buffer i, or nil if out of range.
func (r *Runner) Input(i int) *TensorBuffer {
	if r == nil || i < 0 || i >= len(r.inBufs) {
		return nil
	}
	return r.inBufs[i]
}

// Output returns bound output buffer i, or nil if out of range.
func (r *Runner) Output(i int) *TensorBuffer {
	if r == nil || i < 0 || i >= len(r.outBufs) {
		return nil
	}
	return r.outBufs[i]
}

// InputByName returns the bound input buffer named name, or nil if absent.
func (r *Runner) InputByName(name string) *TensorBuffer {
	if r == nil || r.inIndex == nil {
		return nil
	}
	idx, ok := r.inIndex[name]
	if !ok {
		return nil
	}
	return r.Input(idx)
}

// OutputByName returns the bound output buffer named name, or nil if absent.
func (r *Runner) OutputByName(name string) *TensorBuffer {
	if r == nil || r.outIndex == nil {
		return nil
	}
	idx, ok := r.outIndex[name]
	if !ok {
		return nil
	}
	return r.Output(idx)
}

func (r *Runner) setTensorNames(inNames, outNames []string) {
	if len(inNames) > 0 {
		r.inIndex = make(map[string]int, len(inNames))
		for i, name := range inNames {
			if name != "" {
				r.inIndex[name] = i
			}
		}
	}
	if len(outNames) > 0 {
		r.outIndex = make(map[string]int, len(outNames))
		for i, name := range outNames {
			if name != "" {
				r.outIndex[name] = i
			}
		}
	}
}

// NumInputs returns the number of bound input buffers, or 0 if r is nil.
func (r *Runner) NumInputs() int {
	if r == nil {
		return 0
	}
	return len(r.inBufs)
}

// NumOutputs returns the number of bound output buffers, or 0 if r is nil.
func (r *Runner) NumOutputs() int {
	if r == nil {
		return 0
	}
	return len(r.outBufs)
}

// Signature returns the signature metadata bound to r, or nil if closed or unavailable.
func (r *Runner) Signature() *Signature {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return nil
	}
	return r.sig
}

// ParsedMetadata reads and parses the embedded "TFLITE_METADATA" FlatBuffer
// from r's underlying model.
func (r *Runner) ParsedMetadata() (*ModelMetadata, error) {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return nil, ErrClosed
	}
	if r.model == nil {
		return nil, &Error{Op: "Runner.ParsedMetadata", Sentinel: ErrNotFound, Msg: "model metadata unavailable"}
	}
	return r.model.ParsedMetadata()
}

// SetDispatchAnnotation sets an NPU/delegate dispatch annotation on r's
// bound signature.
func (r *Runner) SetDispatchAnnotation(key, value string) error {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return ErrClosed
	}
	return r.cm.SetDispatchAnnotation(r.sig.Index(), key, value)
}

// DispatchAnnotation looks up an NPU/delegate dispatch annotation on r's
// bound signature.
func (r *Runner) DispatchAnnotation(key string) (string, bool, error) {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return "", false, ErrClosed
	}
	return r.cm.DispatchAnnotation(r.sig.Index(), key)
}

// RemoveDispatchAnnotation removes an NPU/delegate dispatch annotation from
// r's bound signature.
func (r *Runner) RemoveDispatchAnnotation(key string) error {
	if r == nil || r.closed.Load() || !r.cm.valid() {
		return ErrClosed
	}
	return r.cm.RemoveDispatchAnnotation(r.sig.Index(), key)
}

// Close unpins the runner's argument slots (and closes buffers if owned).
// Pooled Runners owned by a RunnerPool cannot be closed directly and return
// ErrInvalidArgument; return them with RunnerPool.Release instead.
func (r *Runner) Close() error {
	if r == nil {
		return nil
	}
	if r.slot != nil {
		return &Error{
			Op:       "Runner.Close",
			Sentinel: ErrInvalidArgument,
			Msg:      "cannot close pooled Runner directly; return it via RunnerPool.Release or close the RunnerPool",
		}
	}
	return r.closeInternal()
}

func (r *Runner) closeInternal() error {
	if r == nil || r.closed.Swap(true) {
		return nil
	}
	untrackHandle(r)
	r.pin.Unpin()
	if !r.ownedBufs {
		return nil
	}
	errs := make([]error, 0, len(r.inBufs)+len(r.outBufs))
	for _, b := range r.inBufs {
		errs = append(errs, b.Close())
	}
	for _, b := range r.outBufs {
		errs = append(errs, b.Close())
	}
	return errors.Join(errs...)
}

func resolveSignatureFromBuffers(sig *Signature, inBufs, outBufs []*TensorBuffer) *Signature {
	if sig == nil {
		return nil
	}
	cloned := &Signature{
		key:     sig.key,
		index:   sig.index,
		inputs:  cloneTensorSpecs(sig.inputs),
		outputs: cloneTensorSpecs(sig.outputs),
	}
	if len(inBufs) == len(cloned.inputs) {
		for i, b := range inBufs {
			if tt, err := b.TensorType(); err == nil && !tt.Unranked && !tt.IsDynamic() {
				cloned.inputs[i].Type.Shape = tt.Shape
				cloned.inputs[i].Type.HasStrides = tt.HasStrides
				cloned.inputs[i].Type.Strides = tt.Strides
				cloned.inputs[i].Type.Unranked = false
			}
		}
	}
	if len(outBufs) == len(cloned.outputs) {
		for i, b := range outBufs {
			if tt, err := b.TensorType(); err == nil && !tt.Unranked && !tt.IsDynamic() {
				cloned.outputs[i].Type.Shape = tt.Shape
				cloned.outputs[i].Type.HasStrides = tt.HasStrides
				cloned.outputs[i].Type.Strides = tt.Strides
				cloned.outputs[i].Type.Unranked = false
			}
		}
	}
	return cloned
}
