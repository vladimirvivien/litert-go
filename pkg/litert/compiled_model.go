package litert

import (
	"context"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// CompiledModel owns an accelerator-compiled LiteRtCompiledModel handle.
type CompiledModel struct {
	syms             *capi.Symbols
	handle           uintptr
	env              *Environment
	model            *Model
	sigs             []*Signature
	defaultSig       *Signature
	externalPins     []*pinnedHostRef
	resizedSigs      map[int]bool
	everResized      map[int]bool
	pin              runtime.Pinner
	cancel           cancelSlot
	cancelPinned     bool
	cancelRegistered bool
	closed           atomic.Bool
}

// npuCompileMu serializes LiteRtCreateCompiledModel calls targeting AccelNPU;
// LiteRT 2.5.0 does not guarantee concurrent NPU model compilation safety.
// Global lock acquisition order across compilation is:
// npuCompileMu -> Model.compileMu -> Options.mu.
var npuCompileMu sync.Mutex

func acquireCompileLocks(model *Model, opts *Options) func() {
	needNPU := opts != nil && Accelerator(opts.accel.Load())&AccelNPU != 0
	for {
		if needNPU {
			npuCompileMu.Lock()
		}
		model.compileMu.Lock()
		if opts != nil {
			opts.mu.Lock()
			if !needNPU && Accelerator(opts.accel.Load())&AccelNPU != 0 {
				opts.mu.Unlock()
				model.compileMu.Unlock()
				needNPU = true
				continue
			}
		}
		return func() {
			if opts != nil {
				opts.mu.Unlock()
			}
			model.compileMu.Unlock()
			if needNPU {
				npuCompileMu.Unlock()
			}
		}
	}
}

// Compile compiles model for env using opts (or nil for default CPU options).
func Compile(env *Environment, model *Model, opts *Options) (*CompiledModel, error) {
	if !env.valid() || !model.valid() {
		return nil, ErrClosed
	}

	unlock := acquireCompileLocks(model, opts)
	if !env.valid() || !model.valid() {
		unlock()
		return nil, ErrClosed
	}
	var optHandle uintptr
	if opts != nil {
		if !opts.valid() {
			unlock()
			return nil, ErrClosed
		}
		optHandle = opts.handle
	}

	var pin runtime.Pinner
	e := env.handle
	m := model.handle
	var handle uintptr
	st, callErr := env.syms.CreateCompiledModel.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &m),
		capi.Ptr(&pin, &optHandle),
		capi.Out(&pin, &handle),
	)
	pin.Unpin()
	if err := statusErr("LiteRtCreateCompiledModel", st, callErr); err != nil {
		unlock()
		return nil, err
	}
	var externalPins []*pinnedHostRef
	if opts != nil {
		externalPins = opts.retainExternalPinsLocked()
	}
	unlock()

	cm := &CompiledModel{
		syms:         env.syms,
		handle:       handle,
		env:          env,
		model:        model,
		externalPins: externalPins,
	}
	trackHandle(cm)

	sigs, sErr := model.Signatures()
	if sErr != nil {
		_ = cm.Close()
		return nil, sErr
	}
	defaultSig, dErr := model.DefaultSignature()
	if dErr != nil {
		_ = cm.Close()
		return nil, dErr
	}
	cm.sigs = sigs
	cm.defaultSig = defaultSig
	cm.enrichStaticOutputShapes()
	return cm, nil
}

// enrichStaticOutputShapes populates concrete post-allocation output shapes for
// signatures whose inputs are static but whose FlatBuffer output shapes are
// empty or unranked (for example TFLite_Detection_PostProcess SSD models).
func (c *CompiledModel) enrichStaticOutputShapes() {
	seen := make(map[*Signature]struct{}, len(c.sigs)+1)
	enrich := func(s *Signature) {
		if s == nil {
			return
		}
		if _, ok := seen[s]; ok {
			return
		}
		seen[s] = struct{}{}
		for _, sp := range s.inputs {
			if sp.Type.IsDynamic() {
				return
			}
		}
		needsEnrich := false
		for _, sp := range s.outputs {
			if sp.Type.Unranked || len(sp.Type.Shape) == 0 {
				needsEnrich = true
				break
			}
		}
		if !needsEnrich {
			return
		}
		// Pass updateAllocation=true so runtimes that defer AllocateTensors
		// until first layout update populate concrete post-allocation shapes
		// and output buffer requirements for static-input graphs.
		layouts, err := c.OutputLayouts(s.index, true)
		if err != nil {
			return
		}
		for i := range min(len(s.outputs), len(layouts)) {
			if !s.outputs[i].Type.Unranked && len(s.outputs[i].Type.Shape) > 0 {
				continue
			}
			sh := layouts[i].Shape
			if len(sh) > 0 && !sh.IsDynamic() {
				s.outputs[i].Type.Shape = sh
				s.outputs[i].Type.HasStrides = layouts[i].HasStrides
				s.outputs[i].Type.Strides = layouts[i].Strides
				s.outputs[i].Type.Unranked = false
			}
		}
	}
	for _, s := range c.sigs {
		enrich(s)
	}
	enrich(c.defaultSig)
}

// Close destroys the compiled model and releases pinned cancellation and
// external-tensor-binding state.
func (c *CompiledModel) Close() error {
	if c == nil || c.closed.Swap(true) {
		return nil
	}
	untrackHandle(c)

	var err error
	if c.handle != 0 && c.syms != nil {
		var pin runtime.Pinner
		h := c.handle
		err = statusErr("LiteRtDestroyCompiledModel", 0, c.syms.DestroyCompiledModel.CallVoid(capi.Ptr(&pin, &h)))
		pin.Unpin()
	}
	c.pin.Unpin()
	for _, ref := range c.externalPins {
		ref.release()
	}
	c.externalPins = nil
	return err
}

func (c *CompiledModel) valid() bool {
	return c != nil && !c.closed.Load() && c.handle != 0 && c.syms != nil
}

// Signatures returns cached signatures exposed by the underlying model, or nil if closed.
func (c *CompiledModel) Signatures() []*Signature {
	if !c.valid() {
		return nil
	}
	return slices.Clone(c.sigs)
}

// DefaultSignature returns the model's primary signature or main subgraph metadata.
func (c *CompiledModel) DefaultSignature() *Signature {
	if !c.valid() {
		return nil
	}
	return c.defaultSig
}

// Signature returns cached signature metadata for key.
func (c *CompiledModel) Signature(key string) (*Signature, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	for _, s := range c.sigs {
		if s.Key() == key {
			return s, nil
		}
	}
	if c.defaultSig != nil && c.defaultSig.Key() == key {
		return c.defaultSig, nil
	}
	return nil, &Error{Op: "CompiledModel.Signature", Sentinel: ErrNotFound, Msg: fmt.Sprintf("signature %q not found", key)}
}

// ParsedMetadata reads and parses the embedded "TFLITE_METADATA" FlatBuffer
// from c's underlying model.
func (c *CompiledModel) ParsedMetadata() (*ModelMetadata, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	if c.model == nil {
		return nil, &Error{Op: "CompiledModel.ParsedMetadata", Sentinel: ErrNotFound, Msg: "model metadata unavailable"}
	}
	return c.model.ParsedMetadata()
}

func (c *CompiledModel) signatureAt(op string, sig int) (*Signature, error) {
	if sig < 0 {
		return nil, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("negative signature %d", sig)}
	}
	if len(c.sigs) == 0 {
		if sig == 0 && c.defaultSig != nil {
			return c.defaultSig, nil
		}
		return nil, &Error{Op: op, Sentinel: ErrIndexOOB, Msg: fmt.Sprintf("signature index %d out of range", sig)}
	}
	if sig >= len(c.sigs) {
		return nil, &Error{Op: op, Sentinel: ErrIndexOOB, Msg: fmt.Sprintf("signature index %d out of range", sig)}
	}
	return c.sigs[sig], nil
}

func (c *CompiledModel) resolveSignatureByKey(op, sigKey string) (*Signature, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	if sigKey == "" {
		if c.defaultSig == nil {
			return nil, &Error{Op: op, Sentinel: ErrNotFound, Msg: "model has no default signature"}
		}
		return c.defaultSig, nil
	}
	return c.Signature(sigKey)
}

func (c *CompiledModel) resolveSignature(op string, sel sigSelector) (*Signature, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	if sel.hasKey && sel.hasIndex {
		return nil, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "cannot specify both signature key and index"}
	}
	if sel.hasKey {
		return c.Signature(sel.key)
	}
	if sel.hasIndex {
		return c.signatureAt(op, sel.index)
	}
	if c.defaultSig == nil {
		return nil, &Error{Op: op, Sentinel: ErrNotFound, Msg: "model has no default signature"}
	}
	return c.defaultSig, nil
}

// FullyAccelerated reports whether all operations delegated to requested accelerators.
func (c *CompiledModel) FullyAccelerated() (bool, error) {
	if !c.valid() {
		return false, ErrClosed
	}
	return c.queryBool(c.syms.CompiledModelIsFullyAccelerated, "LiteRtCompiledModelIsFullyAccelerated")
}

// NonCPUFullyAccelerated reports whether 100% of ops delegated to non-CPU accelerators.
func (c *CompiledModel) NonCPUFullyAccelerated() (bool, error) {
	if !c.valid() {
		return false, ErrClosed
	}
	return c.queryBool(c.syms.CompiledModelIsNonCpuFullyAccelerated, "LiteRtCompiledModelIsNonCpuFullyAccelerated")
}

func (c *CompiledModel) queryBool(fn *capi.LazyFun, op string) (bool, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var out byte
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr(op, st, callErr); err != nil {
		return false, err
	}
	return out != 0, nil
}

// LastInferenceDuration returns the runtime-measured duration of the last run.
func (c *CompiledModel) LastInferenceDuration() (time.Duration, error) {
	if !c.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var ns int64
	st, callErr := c.syms.GetCompiledModelLastInferenceDuration.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &ns),
	)
	if err := statusErr("LiteRtGetCompiledModelLastInferenceDuration", st, callErr); err != nil {
		return 0, err
	}
	if ns < 0 {
		return 0, nil
	}
	return time.Duration(ns) * time.Nanosecond, nil
}

// DelegationMetrics returns node and partition counts per delegated accelerator.
func (c *CompiledModel) DelegationMetrics() (DelegationMetrics, error) {
	if !c.valid() {
		return DelegationMetrics{}, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var dm uintptr
	st, callErr := c.syms.CompiledModelGetDelegationMetrics.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &dm),
	)
	if err := statusErr("LiteRtCompiledModelGetDelegationMetrics", st, callErr); err != nil {
		return DelegationMetrics{}, err
	}
	if dm == 0 {
		return DelegationMetrics{}, nil
	}

	var totalNodes int32
	st, callErr = c.syms.GetDelegationMetricsTotalNodeCount.CallStatus(
		&pin,
		capi.Ptr(&pin, &dm),
		capi.Out(&pin, &totalNodes),
	)
	if err := statusErr("LiteRtGetDelegationMetricsTotalNodeCount", st, callErr); err != nil {
		return DelegationMetrics{}, err
	}

	var numAccels uint64
	st, callErr = c.syms.GetNumDelegationMetricsAccelerators.CallStatus(
		&pin,
		capi.Ptr(&pin, &dm),
		capi.Out(&pin, &numAccels),
	)
	if err := statusErr("LiteRtGetNumDelegationMetricsAccelerators", st, callErr); err != nil {
		return DelegationMetrics{}, err
	}

	accels := make([]AcceleratorDelegation, 0, numAccels)
	for i := range numAccels {
		ad, adErr := c.readAcceleratorDelegation(dm, i)
		if adErr != nil {
			return DelegationMetrics{}, adErr
		}
		accels = append(accels, ad)
	}
	return DelegationMetrics{
		TotalNodeCount: int(totalNodes),
		Accelerators:   accels,
	}, nil
}

func (c *CompiledModel) readAcceleratorDelegation(dm uintptr, index uint64) (AcceleratorDelegation, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	dmH := dm
	idx := index
	var am uintptr
	st, callErr := c.syms.GetDelegationMetricsAccelerator.CallStatus(
		&pin,
		capi.Ptr(&pin, &dmH),
		capi.Ptr(&pin, &idx),
		capi.Out(&pin, &am),
	)
	if err := statusErr("LiteRtGetDelegationMetricsAccelerator", st, callErr); err != nil {
		return AcceleratorDelegation{}, err
	}

	var namePtr unsafe.Pointer
	st, callErr = c.syms.GetAcceleratorDelegationMetricsName.CallStatus(&pin, capi.Ptr(&pin, &am), capi.Out(&pin, &namePtr))
	if err := statusErr("LiteRtGetAcceleratorDelegationMetricsName", st, callErr); err != nil {
		return AcceleratorDelegation{}, err
	}

	var hw int32
	st, callErr = c.syms.GetAcceleratorDelegationMetricsHardwareType.CallStatus(&pin, capi.Ptr(&pin, &am), capi.Out(&pin, &hw))
	if err := statusErr("LiteRtGetAcceleratorDelegationMetricsHardwareType", st, callErr); err != nil {
		return AcceleratorDelegation{}, err
	}

	var nodes int32
	st, callErr = c.syms.GetAcceleratorDelegationMetricsDelegatedCount.CallStatus(&pin, capi.Ptr(&pin, &am), capi.Out(&pin, &nodes))
	if err := statusErr("LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount", st, callErr); err != nil {
		return AcceleratorDelegation{}, err
	}

	var parts int32
	st, callErr = c.syms.GetAcceleratorDelegationMetricsPartitionCount.CallStatus(&pin, capi.Ptr(&pin, &am), capi.Out(&pin, &parts))
	if err := statusErr("LiteRtGetAcceleratorDelegationMetricsPartitionCount", st, callErr); err != nil {
		return AcceleratorDelegation{}, err
	}

	return AcceleratorDelegation{
		Name:               capi.GoString(namePtr),
		HardwareType:       Accelerator(hw),
		DelegatedNodeCount: int(nodes),
		PartitionCount:     int(parts),
	}, nil
}

// Errors retrieves error messages buffered on the compiled model when buffer
// error reporting is enabled.
func (c *CompiledModel) Errors() (string, error) {
	if !c.valid() {
		return "", ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var out unsafe.Pointer
	st, callErr := c.syms.CompiledModelGetErrorMessages.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtCompiledModelGetErrorMessages", st, callErr); err != nil {
		return "", err
	}
	if out == nil {
		return "", nil
	}
	msg := capi.GoString(out)
	capi.Free(out)
	return msg, nil
}

// ClearErrors clears buffered errors on the compiled model.
func (c *CompiledModel) ClearErrors() error {
	if !c.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	st, callErr := c.syms.CompiledModelClearErrors.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr("LiteRtCompiledModelClearErrors", st, callErr)
}

// ResizeInput strictly resizes a signature input declaring dynamic dimensions.
func (c *CompiledModel) ResizeInput(sig, input int, dims []int32) error {
	if !c.valid() {
		return ErrClosed
	}
	return c.resizeInput(c.syms.CompiledModelResizeInputTensor, "LiteRtCompiledModelResizeInputTensor", sig, input, dims)
}

// ResizeInputNonStrict resizes a signature input even when its declared shape
// is static; follow with OutputLayouts(sig, true).
func (c *CompiledModel) ResizeInputNonStrict(sig, input int, dims []int32) error {
	if !c.valid() {
		return ErrClosed
	}
	return c.resizeInput(c.syms.CompiledModelResizeInputTensorNonStrict, "LiteRtCompiledModelResizeInputTensorNonStrict", sig, input, dims)
}

func (c *CompiledModel) resizeInput(fn *capi.LazyFun, op string, sig, input int, dims []int32) error {
	if sig < 0 || input < 0 || len(dims) == 0 {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "invalid signature, input index, or empty dims"}
	}
	if tensor.Shape(dims).IsDynamic() {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("resize dims %s contain dynamic dimension", tensor.Shape(dims).String())}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	s := uint64(sig)
	in := uint64(input)
	pin.Pin(&dims[0])
	dimsPtr := unsafe.Pointer(&dims[0])
	nd := uint64(len(dims))

	st, callErr := fn.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
		capi.Ptr(&pin, &in),
		capi.Ptr(&pin, &dimsPtr),
		capi.Ptr(&pin, &nd),
	)
	if err := statusErr(op, st, callErr); err != nil {
		return err
	}
	if c.resizedSigs == nil {
		c.resizedSigs = make(map[int]bool)
	}
	if c.everResized == nil {
		c.everResized = make(map[int]bool)
	}
	c.resizedSigs[sig] = true
	c.everResized[sig] = true
	return nil
}

func layoutFromCAPI(l capi.Layout) Layout {
	return Layout{
		Shape:      tensor.Shape(l.Dimensions),
		HasStrides: l.HasStrides,
		Strides:    l.Strides,
	}
}

// InputLayout returns the current resolved input layout (shape & strides) after
// any ResizeInput calls.
func (c *CompiledModel) InputLayout(sig, input int) (Layout, error) {
	if !c.valid() {
		return Layout{}, ErrClosed
	}
	if sig < 0 || input < 0 {
		return Layout{}, &Error{Op: "InputLayout", Sentinel: ErrInvalidArgument}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	s := uint64(sig)
	in := uint64(input)
	raw := make([]byte, capi.LayoutSize)
	pin.Pin(&raw[0])
	rawPtr := unsafe.Pointer(&raw[0])

	st, callErr := c.syms.GetCompiledModelInputTensorLayout.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
		capi.Ptr(&pin, &in),
		capi.Ptr(&pin, &rawPtr),
	)
	if err := statusErr("LiteRtGetCompiledModelInputTensorLayout", st, callErr); err != nil {
		return Layout{}, err
	}
	layout, decErr := capi.DecodeLayout(raw)
	if decErr != nil {
		return Layout{}, &Error{Op: "DecodeLayout", Sentinel: ErrInvalidArgument, Cause: decErr}
	}
	return layoutFromCAPI(layout), nil
}

// OutputLayouts returns current output layouts for sig. Set updateAllocation
// true after resizing inputs to propagate shape updates through the graph.
func (c *CompiledModel) OutputLayouts(sig int, updateAllocation bool) ([]Layout, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	s, err := c.signatureAt("OutputLayouts", sig)
	if err != nil {
		return nil, err
	}
	numOutputs := len(s.outputs)
	if numOutputs == 0 {
		if updateAllocation {
			delete(c.resizedSigs, sig)
		}
		return nil, nil
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	sigIdx := uint64(sig)
	n := uint64(numOutputs)
	raw := make([]byte, numOutputs*capi.LayoutSize)
	pin.Pin(&raw[0])
	rawPtr := unsafe.Pointer(&raw[0])
	var upd uint8
	if updateAllocation {
		upd = 1
	}

	st, callErr := c.syms.GetCompiledModelOutputTensorLayouts.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &sigIdx),
		capi.Ptr(&pin, &n),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &upd),
	)
	if err := statusErr("LiteRtGetCompiledModelOutputTensorLayouts", st, callErr); err != nil {
		return nil, err
	}
	layouts := make([]Layout, numOutputs)
	for i := range numOutputs {
		off := i * capi.LayoutSize
		l, decErr := capi.DecodeLayout(raw[off : off+capi.LayoutSize])
		if decErr != nil {
			return nil, &Error{Op: "DecodeLayout", Sentinel: ErrInvalidArgument, Cause: decErr}
		}
		layouts[i] = layoutFromCAPI(l)
	}
	if updateAllocation {
		delete(c.resizedSigs, sig)
	}
	return layouts, nil
}

// InputBufferRequirements queries size, alignment, and supported storage types
// for input index on sig.
func (c *CompiledModel) InputBufferRequirements(sig, input int) (BufferRequirements, error) {
	if !c.valid() {
		return BufferRequirements{}, ErrClosed
	}
	return c.bufferRequirements(c.syms.GetCompiledModelInputBufferRequirements, "LiteRtGetCompiledModelInputBufferRequirements", sig, input)
}

// OutputBufferRequirements queries size, alignment, and supported storage types
// for output index on sig.
func (c *CompiledModel) OutputBufferRequirements(sig, output int) (BufferRequirements, error) {
	if !c.valid() {
		return BufferRequirements{}, ErrClosed
	}
	return c.bufferRequirements(c.syms.GetCompiledModelOutputBufferRequirements, "LiteRtGetCompiledModelOutputBufferRequirements", sig, output)
}

func (c *CompiledModel) bufferRequirements(fn *capi.LazyFun, op string, sig, idx int) (BufferRequirements, error) {
	if sig < 0 || idx < 0 {
		return BufferRequirements{}, &Error{Op: op, Sentinel: ErrInvalidArgument}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	s := uint64(sig)
	i := uint64(idx)
	var req uintptr
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Ptr(&pin, &s), capi.Ptr(&pin, &i), capi.Out(&pin, &req))
	if err := statusErr(op, st, callErr); err != nil {
		return BufferRequirements{}, err
	}

	var size uint64
	st, callErr = c.syms.GetTensorBufferRequirementsBufferSize.CallStatus(&pin, capi.Ptr(&pin, &req), capi.Out(&pin, &size))
	if err := statusErr("LiteRtGetTensorBufferRequirementsBufferSize", st, callErr); err != nil {
		return BufferRequirements{}, err
	}

	var align uint64
	st, callErr = c.syms.GetTensorBufferRequirementsAlignment.CallStatus(&pin, capi.Ptr(&pin, &req), capi.Out(&pin, &align))
	if err := statusErr("LiteRtGetTensorBufferRequirementsAlignment", st, callErr); err != nil {
		return BufferRequirements{}, err
	}

	var numTypes int32
	st, callErr = c.syms.GetNumTensorBufferRequirementsSupportedTypes.CallStatus(&pin, capi.Ptr(&pin, &req), capi.Out(&pin, &numTypes))
	if err := statusErr("LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes", st, callErr); err != nil {
		return BufferRequirements{}, err
	}

	types := make([]BufferType, 0, max(int(numTypes), 1))
	if numTypes <= 0 {
		types = append(types, BufferHostMemory)
	} else {
		for ti := range int(numTypes) {
			var bt int32
			tIdx := int32(ti)
			st, callErr = c.syms.GetTensorBufferRequirementsSupportedType.CallStatus(
				&pin,
				capi.Ptr(&pin, &req),
				capi.Ptr(&pin, &tIdx),
				capi.Out(&pin, &bt),
			)
			if err := statusErr("LiteRtGetTensorBufferRequirementsSupportedTensorBufferType", st, callErr); err != nil {
				return BufferRequirements{}, err
			}
			types = append(types, BufferType(bt))
		}
	}

	return BufferRequirements{
		BufferSize:     size,
		Alignment:      align,
		SupportedTypes: types,
	}, nil
}

// CreateInputBuffer allocates an optimal TensorBuffer for input index of sig,
// resolving active post-resize dimensions when present.
func (c *CompiledModel) CreateInputBuffer(sig, input int) (*TensorBuffer, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	s, err := c.signatureAt("CreateInputBuffer", sig)
	if err != nil {
		return nil, err
	}
	if input < 0 || input >= len(s.inputs) {
		return nil, &Error{Op: "CreateInputBuffer", Sentinel: ErrIndexOOB, Msg: fmt.Sprintf("input index %d out of range", input)}
	}
	tt := cloneTensorType(s.inputs[input].Type)
	if layout, lErr := c.InputLayout(sig, input); lErr == nil && !layout.Shape.IsDynamic() {
		tt.Shape = layout.Shape
		tt.HasStrides = layout.HasStrides
		tt.Strides = layout.Strides
	}
	if tt.IsDynamic() || tt.Unranked {
		return nil, &Error{
			Op:       "CreateInputBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input %q (%s) has dynamic or unranked shape; call ResizeInput first", s.inputs[input].Name, tt.Shape.String()),
		}
	}
	return c.createBufferFromRequirements(
		c.syms.GetCompiledModelInputBufferRequirements,
		"LiteRtGetCompiledModelInputBufferRequirements",
		sig, input, tt,
	)
}

// CreateOutputBuffer allocates an optimal TensorBuffer for output index of sig,
// resolving active post-resize dimensions when present.
func (c *CompiledModel) CreateOutputBuffer(sig, output int) (*TensorBuffer, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	s, err := c.signatureAt("CreateOutputBuffer", sig)
	if err != nil {
		return nil, err
	}
	if output < 0 || output >= len(s.outputs) {
		return nil, &Error{Op: "CreateOutputBuffer", Sentinel: ErrIndexOOB, Msg: fmt.Sprintf("output index %d out of range", output)}
	}
	tt := cloneTensorType(s.outputs[output].Type)
	if layouts, lErr := c.OutputLayouts(sig, c.resizedSigs[sig]); lErr == nil && output < len(layouts) &&
		!layouts[output].Shape.IsDynamic() && (len(layouts[output].Shape) > 0 || len(tt.Shape) == 0 || c.everResized[sig]) {
		tt.Shape = layouts[output].Shape
		tt.HasStrides = layouts[output].HasStrides
		tt.Strides = layouts[output].Strides
	}
	if tt.IsDynamic() || tt.Unranked {
		return nil, &Error{
			Op:       "CreateOutputBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("output %q (%s) has dynamic or unranked shape; call ResizeInput first", s.outputs[output].Name, tt.Shape.String()),
		}
	}
	return c.createBufferFromRequirements(
		c.syms.GetCompiledModelOutputBufferRequirements,
		"LiteRtGetCompiledModelOutputBufferRequirements",
		sig, output, tt,
	)
}

// CreateInputBuffers allocates optimal TensorBuffers for every input of sig.
func (c *CompiledModel) CreateInputBuffers(sig int) ([]*TensorBuffer, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	s, err := c.signatureAt("CreateInputBuffers", sig)
	if err != nil {
		return nil, err
	}
	bufs := make([]*TensorBuffer, len(s.inputs))
	for i := range s.inputs {
		b, bErr := c.CreateInputBuffer(sig, i)
		if bErr != nil {
			closeBuffers(bufs[:i])
			return nil, bErr
		}
		bufs[i] = b
	}
	return bufs, nil
}

// CreateOutputBuffers allocates optimal TensorBuffers for every output of sig.
func (c *CompiledModel) CreateOutputBuffers(sig int) ([]*TensorBuffer, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	s, err := c.signatureAt("CreateOutputBuffers", sig)
	if err != nil {
		return nil, err
	}
	var layouts []Layout
	if len(s.outputs) > 0 {
		layouts, _ = c.OutputLayouts(sig, c.resizedSigs[sig])
	}
	bufs := make([]*TensorBuffer, len(s.outputs))
	for i, sp := range s.outputs {
		tt := cloneTensorType(sp.Type)
		if i < len(layouts) && !layouts[i].Shape.IsDynamic() &&
			(len(layouts[i].Shape) > 0 || len(tt.Shape) == 0 || c.everResized[sig]) {
			tt.Shape = layouts[i].Shape
			tt.HasStrides = layouts[i].HasStrides
			tt.Strides = layouts[i].Strides
		}
		if tt.IsDynamic() || tt.Unranked {
			closeBuffers(bufs[:i])
			return nil, &Error{
				Op:       "CreateOutputBuffers",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("output %q (%s) has dynamic or unranked shape; call ResizeInput first", sp.Name, tt.Shape.String()),
			}
		}
		b, bErr := c.createBufferFromRequirements(
			c.syms.GetCompiledModelOutputBufferRequirements,
			"LiteRtGetCompiledModelOutputBufferRequirements",
			sig, i, tt,
		)
		if bErr != nil {
			closeBuffers(bufs[:i])
			return nil, bErr
		}
		bufs[i] = b
	}
	return bufs, nil
}

// CreateInputBufferByName allocates an optimal TensorBuffer for named input tensor
// on sigKey (using the default signature when sigKey is empty).
func (c *CompiledModel) CreateInputBufferByName(sigKey, name string) (*TensorBuffer, error) {
	s, err := c.resolveSignatureByKey("CreateInputBufferByName", sigKey)
	if err != nil {
		return nil, err
	}
	_, idx, err := s.InputSpec(name)
	if err != nil {
		return nil, err
	}
	return c.CreateInputBuffer(s.Index(), idx)
}

// CreateOutputBufferByName allocates an optimal TensorBuffer for named output tensor
// on sigKey (using the default signature when sigKey is empty).
func (c *CompiledModel) CreateOutputBufferByName(sigKey, name string) (*TensorBuffer, error) {
	s, err := c.resolveSignatureByKey("CreateOutputBufferByName", sigKey)
	if err != nil {
		return nil, err
	}
	_, idx, err := s.OutputSpec(name)
	if err != nil {
		return nil, err
	}
	return c.CreateOutputBuffer(s.Index(), idx)
}

func (c *CompiledModel) createBufferFromRequirements(reqFn *capi.LazyFun, reqOp string, sig, idx int, tensorType TensorType) (*TensorBuffer, error) {
	if !c.valid() || !c.env.valid() {
		return nil, ErrClosed
	}
	if sig < 0 || idx < 0 {
		return nil, &Error{Op: reqOp, Sentinel: ErrInvalidArgument}
	}
	if tensorType.IsDynamic() {
		return nil, &Error{
			Op:       "CreateManagedTensorBufferFromRequirements",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("cannot create tensor buffer with dynamic shape %s", tensorType.Shape.String()),
		}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("CreateManagedTensorBufferFromRequirements", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	s := uint64(sig)
	i := uint64(idx)
	var req uintptr
	st, callErr := reqFn.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Ptr(&pin, &s), capi.Ptr(&pin, &i), capi.Out(&pin, &req))
	if err := statusErr(reqOp, st, callErr); err != nil {
		return nil, err
	}

	envH := c.env.handle
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	var bufHandle uintptr
	st, callErr = c.syms.CreateManagedTensorBufferFromRequirements.CallStatus(
		&pin,
		capi.Ptr(&pin, &envH),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &req),
		capi.Out(&pin, &bufHandle),
	)
	if err := statusErr("LiteRtCreateManagedTensorBufferFromRequirements", st, callErr); err != nil {
		return nil, err
	}
	b := &TensorBuffer{syms: c.syms, handle: bufHandle}
	trackHandle(b)
	return b, nil
}

// Run executes signature sig synchronously with cancellation support via ctx.
func (c *CompiledModel) Run(ctx context.Context, sig int, inputs, outputs []*TensorBuffer) error {
	return c.runSync(ctx, "Run", sig, inputs, outputs, nil, false)
}

// RunWithOptions executes signature sig synchronously with per-run LiteRtOptions
// (or nil for default execution options) and cancellation support via ctx.
func (c *CompiledModel) RunWithOptions(ctx context.Context, sig int, inputs, outputs []*TensorBuffer, opts *Options) error {
	return c.runSync(ctx, "RunWithOptions", sig, inputs, outputs, opts, true)
}

func (c *CompiledModel) runSync(ctx context.Context, op string, sig int, inputs, outputs []*TensorBuffer, opts *Options, withOpts bool) error {
	if !c.valid() {
		return ErrClosed
	}
	var optHandle uintptr
	if opts != nil {
		if !opts.valid() {
			return ErrClosed
		}
		optHandle = opts.handle
	}
	if sig < 0 {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("negative signature %d", sig)}
	}
	cleanup, err := c.armCancel(op, ctx)
	if err != nil {
		return err
	}
	if cleanup != nil {
		defer cleanup()
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	inHandles, inPtr, err := pinBufferHandles(&pin, inputs)
	if err != nil {
		return err
	}
	outHandles, outPtr, err := pinBufferHandles(&pin, outputs)
	if err != nil {
		return err
	}
	runtime.KeepAlive(inHandles)
	runtime.KeepAlive(outHandles)

	h := c.handle
	s := uint64(sig)
	nin := uint64(len(inputs))
	nout := uint64(len(outputs))

	var st int32
	var callErr error
	cOp := "LiteRtRunCompiledModel"
	if withOpts {
		cOp = "LiteRtRunCompiledModelWithOptions"
		oh := optHandle
		st, callErr = c.syms.RunCompiledModelWithOptions.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &s),
			capi.Ptr(&pin, &nin),
			capi.Ptr(&pin, &inPtr),
			capi.Ptr(&pin, &nout),
			capi.Ptr(&pin, &outPtr),
			capi.Ptr(&pin, &oh),
		)
		runtime.KeepAlive(opts)
	} else {
		st, callErr = c.syms.RunCompiledModel.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &s),
			capi.Ptr(&pin, &nin),
			capi.Ptr(&pin, &inPtr),
			capi.Ptr(&pin, &nout),
			capi.Ptr(&pin, &outPtr),
		)
	}
	return statusErrCtx(ctx, cOp, st, callErr)
}

// RunAsync executes signature sig asynchronously when supported by the backend.
// The returned boolean reports whether execution ran asynchronously; when true,
// callers must await output buffers (for example via TensorBuffer.Wait or Lock)
// before reading results or rewriting inputs.
func (c *CompiledModel) RunAsync(ctx context.Context, sig int, inputs, outputs []*TensorBuffer) (bool, error) {
	return c.runAsync(ctx, "RunAsync", sig, inputs, outputs, nil, false)
}

// RunAsyncWithOptions executes signature sig asynchronously with per-run
// LiteRtOptions (or nil for default execution options).
func (c *CompiledModel) RunAsyncWithOptions(ctx context.Context, sig int, inputs, outputs []*TensorBuffer, opts *Options) (bool, error) {
	return c.runAsync(ctx, "RunAsyncWithOptions", sig, inputs, outputs, opts, true)
}

func (c *CompiledModel) runAsync(ctx context.Context, op string, sig int, inputs, outputs []*TensorBuffer, opts *Options, withOpts bool) (bool, error) {
	if !c.valid() {
		return false, ErrClosed
	}
	var optHandle uintptr
	if opts != nil {
		if !opts.valid() {
			return false, ErrClosed
		}
		optHandle = opts.handle
	}
	if sig < 0 {
		return false, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("negative signature %d", sig)}
	}
	cleanup, err := c.armCancel(op, ctx)
	if err != nil {
		return false, err
	}
	if cleanup != nil {
		defer cleanup()
	}

	for _, b := range outputs {
		if b != nil {
			if clearErr := b.ClearEvent(); clearErr != nil {
				return false, clearErr
			}
		}
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	inHandles, inPtr, err := pinBufferHandles(&pin, inputs)
	if err != nil {
		return false, err
	}
	outHandles, outPtr, err := pinBufferHandles(&pin, outputs)
	if err != nil {
		return false, err
	}
	runtime.KeepAlive(inHandles)
	runtime.KeepAlive(outHandles)

	h := c.handle
	s := uint64(sig)
	nin := uint64(len(inputs))
	nout := uint64(len(outputs))
	var asyncFlag byte

	var st int32
	var callErr error
	cOp := "LiteRtRunCompiledModelAsync"
	if withOpts {
		cOp = "LiteRtRunCompiledModelAsyncWithOptions"
		oh := optHandle
		st, callErr = c.syms.RunCompiledModelAsyncWithOptions.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &s),
			capi.Ptr(&pin, &nin),
			capi.Ptr(&pin, &inPtr),
			capi.Ptr(&pin, &nout),
			capi.Ptr(&pin, &outPtr),
			capi.Out(&pin, &asyncFlag),
			capi.Ptr(&pin, &oh),
		)
		runtime.KeepAlive(opts)
	} else {
		st, callErr = c.syms.RunCompiledModelAsync.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &s),
			capi.Ptr(&pin, &nin),
			capi.Ptr(&pin, &inPtr),
			capi.Ptr(&pin, &nout),
			capi.Ptr(&pin, &outPtr),
			capi.Out(&pin, &asyncFlag),
		)
	}
	if runErr := statusErrCtx(ctx, cOp, st, callErr); runErr != nil {
		return false, runErr
	}
	return asyncFlag != 0, nil
}

// Profiler returns the profiler handle owned by CompiledModel.
func (c *CompiledModel) Profiler() (*Profiler, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var ph uintptr
	st, callErr := c.syms.CompiledModelGetProfiler.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &ph))
	if err := statusErr("LiteRtCompiledModelGetProfiler", st, callErr); err != nil {
		return nil, err
	}
	return &Profiler{syms: c.syms, handle: ph, cm: c}, nil
}

// Profiler wraps a LiteRtProfiler owned by a CompiledModel.
type Profiler struct {
	syms   *capi.Symbols
	handle uintptr
	cm     *CompiledModel
}

func (p *Profiler) valid() bool {
	return p != nil && p.handle != 0 && p.syms != nil && p.cm.valid()
}

// Start begins recording profiler events.
func (p *Profiler) Start() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.StartProfiler, "LiteRtStartProfiler")
}

// Stop stops recording profiler events.
func (p *Profiler) Stop() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.StopProfiler, "LiteRtStopProfiler")
}

// Reset clears recorded profiler events.
func (p *Profiler) Reset() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.ResetProfiler, "LiteRtResetProfiler")
}

func (p *Profiler) callSimple(fn *capi.LazyFun, op string) error {
	var pin runtime.Pinner
	defer pin.Unpin()
	h := p.handle
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr(op, st, callErr)
}

// NumEvents returns the number of captured profiling events.
func (p *Profiler) NumEvents() (int, error) {
	if !p.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := p.handle
	var n int32
	st, callErr := p.syms.GetNumProfilerEvents.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &n))
	if err := statusErr("LiteRtGetNumProfilerEvents", st, callErr); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Summary formats and returns the profiler summary string.
func (p *Profiler) Summary() (string, error) {
	if !p.valid() {
		return "", ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	ph := p.handle
	cmh := p.cm.handle
	var out unsafe.Pointer
	st, callErr := p.syms.GetProfileSummary.CallStatus(
		&pin,
		capi.Ptr(&pin, &ph),
		capi.Ptr(&pin, &cmh),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtGetProfileSummary", st, callErr); err != nil {
		return "", err
	}
	if out == nil {
		return "", nil
	}
	s := capi.GoString(out)
	capi.Free(out)
	return s, nil
}

func pinBufferHandles(pin *runtime.Pinner, bufs []*TensorBuffer) ([]uintptr, unsafe.Pointer, error) {
	if len(bufs) == 0 {
		return nil, nil, nil
	}
	handles := make([]uintptr, len(bufs))
	for i, b := range bufs {
		if !b.valid() {
			return nil, nil, ErrClosed
		}
		handles[i] = b.handle
	}
	pin.Pin(&handles[0])
	return handles, unsafe.Pointer(&handles[0]), nil
}
