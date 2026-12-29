package litert

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// CustomOpKernel implements a Go-backed custom operator kernel invoked by
// LiteRT when compiling and executing .tflite graphs containing matching custom
// operators.
//
// TensorBuffer arguments passed to Run are borrowed views valid strictly for
// the duration of the Run call; callers must not retain them after Run returns.
type CustomOpKernel interface {
	Init(initData []byte) error
	OutputLayouts(inputs []Layout) ([]Layout, error)
	Run(inputs, outputs []*TensorBuffer) error
	Close() error
}

type customOpEntry struct {
	id        uintptr
	syms      *capi.Symbols
	kernel    CustomOpKernel
	refs      atomic.Int32
	pin       runtime.Pinner
	nameBytes []byte
	rawKernel capi.RawCustomOpKernel
}

func (e *customOpEntry) retain() {
	if e != nil {
		e.refs.Add(1)
	}
}

func (e *customOpEntry) release() {
	if e == nil {
		return
	}
	if e.refs.Add(-1) == 0 {
		customOpRegMu.Lock()
		delete(customOpRegistry, e.id)
		customOpRegMu.Unlock()
		e.pin.Unpin()
	}
}

var (
	customOpRegMu    sync.RWMutex
	customOpRegistry = make(map[uintptr]*customOpEntry)
	customOpNextID   atomic.Uintptr

	customOpCBOnce   sync.Once
	customOpInitCB   uintptr
	customOpLayoutCB uintptr
	customOpRunCB    uintptr
	customOpDestCB   uintptr
)

func lookupCustomOp(id uintptr) *customOpEntry {
	customOpRegMu.RLock()
	e := customOpRegistry[id]
	customOpRegMu.RUnlock()
	return e
}

func customOpEntryCount() int {
	customOpRegMu.RLock()
	n := len(customOpRegistry)
	customOpRegMu.RUnlock()
	return n
}

func registerCustomOp(syms *capi.Symbols, name string, kernel CustomOpKernel) *customOpEntry {
	initCustomOpCallbacks()
	id := customOpNextID.Add(1)
	nameBytes := capi.CBytes(name)
	entry := &customOpEntry{
		id:        id,
		syms:      syms,
		kernel:    kernel,
		nameBytes: nameBytes,
		rawKernel: capi.RawCustomOpKernel{
			Init:             customOpInitCB,
			GetOutputLayouts: customOpLayoutCB,
			Run:              customOpRunCB,
			Destroy:          customOpDestCB,
		},
	}
	entry.refs.Store(1)
	entry.pin.Pin(&entry.nameBytes[0])
	entry.pin.Pin(&entry.rawKernel)

	customOpRegMu.Lock()
	customOpRegistry[id] = entry
	customOpRegMu.Unlock()
	return entry
}

func statusForError(err error) Status {
	if err == nil {
		return StatusOk
	}
	var lErr *Error
	if errors.As(err, &lErr) && lErr.Status != StatusOk {
		return lErr.Status
	}
	switch {
	case errors.Is(err, ErrInvalidArgument):
		return StatusErrorInvalidArgument
	case errors.Is(err, ErrUnsupported):
		return StatusErrorUnsupported
	case errors.Is(err, ErrMemoryAllocation):
		return StatusErrorMemoryAllocationFailure
	case errors.Is(err, ErrNotFound):
		return StatusErrorNotFound
	case errors.Is(err, ErrCancelled):
		return StatusCancelled
	case errors.Is(err, ErrIndexOOB):
		return StatusErrorIndexOOB
	case errors.Is(err, ErrShapeInference):
		return StatusErrorShapeInferenceFailed
	default:
		return StatusErrorRuntimeFailure
	}
}

func initCustomOpCallbacks() {
	customOpCBOnce.Do(func() {
		customOpInitCB = purego.NewCallback(customOpInitTrampoline)
		customOpLayoutCB = purego.NewCallback(customOpLayoutsTrampoline)
		customOpRunCB = purego.NewCallback(customOpRunTrampoline)
		customOpDestCB = purego.NewCallback(customOpDestroyTrampoline)
	})
}

func customOpInitTrampoline(userData, initDataAddr, initLen uintptr) (ret uintptr) {
	defer func() {
		if recover() != nil {
			ret = uintptr(StatusErrorRuntimeFailure)
		}
	}()
	entry := lookupCustomOp(userData)
	if entry == nil {
		return uintptr(StatusErrorInvalidArgument)
	}
	var initData []byte
	if initDataAddr != 0 && initLen > 0 {
		if uint64(initLen) > uint64(math.MaxInt) {
			return uintptr(StatusErrorInvalidArgument)
		}
		src := unsafe.Slice((*byte)(capi.AddrToPointer(initDataAddr)), int(initLen))
		initData = make([]byte, len(src))
		copy(initData, src)
	}
	return uintptr(statusForError(entry.kernel.Init(initData)))
}

func customOpLayoutsTrampoline(userData, numIn, inPtr, numOut, outPtr uintptr) (ret uintptr) {
	defer func() {
		if recover() != nil {
			ret = uintptr(StatusErrorRuntimeFailure)
		}
	}()
	entry := lookupCustomOp(userData)
	if entry == nil {
		return uintptr(StatusErrorInvalidArgument)
	}
	if uint64(numIn) > uint64(math.MaxInt)/capi.LayoutSize || uint64(numOut) > uint64(math.MaxInt)/capi.LayoutSize {
		return uintptr(StatusErrorInvalidArgument)
	}
	nIn := int(numIn)
	nOut := int(numOut)

	inLayouts := make([]Layout, nIn)
	if nIn > 0 {
		if inPtr == 0 {
			return uintptr(StatusErrorInvalidArgument)
		}
		rawIn := unsafe.Slice((*byte)(capi.AddrToPointer(inPtr)), nIn*capi.LayoutSize)
		for i := range nIn {
			dec, err := capi.DecodeLayout(rawIn[i*capi.LayoutSize : (i+1)*capi.LayoutSize])
			if err != nil {
				return uintptr(StatusErrorInvalidArgument)
			}
			inLayouts[i] = Layout{
				Shape:      tensor.Shape(dec.Dimensions),
				HasStrides: dec.HasStrides,
				Strides:    dec.Strides,
			}
		}
	}

	outLayouts, err := entry.kernel.OutputLayouts(inLayouts)
	if err != nil {
		return uintptr(statusForError(err))
	}
	if len(outLayouts) != nOut {
		return uintptr(StatusErrorInvalidArgument)
	}
	if nOut > 0 {
		if outPtr == 0 {
			return uintptr(StatusErrorInvalidArgument)
		}
		rawOut := unsafe.Slice((*byte)(capi.AddrToPointer(outPtr)), nOut*capi.LayoutSize)
		for i, l := range outLayouts {
			enc, encErr := capi.EncodeLayout(capi.Layout{
				Rank:       len(l.Shape),
				HasStrides: l.HasStrides,
				Dimensions: l.Shape,
				Strides:    l.Strides,
			})
			if encErr != nil {
				return uintptr(StatusErrorInvalidArgument)
			}
			copy(rawOut[i*capi.LayoutSize:(i+1)*capi.LayoutSize], enc)
		}
	}
	return uintptr(StatusOk)
}

func customOpRunTrampoline(userData, numIn, inPtr, numOut, outPtr uintptr) (ret uintptr) {
	defer func() {
		if recover() != nil {
			ret = uintptr(StatusErrorRuntimeFailure)
		}
	}()
	entry := lookupCustomOp(userData)
	if entry == nil {
		return uintptr(StatusErrorInvalidArgument)
	}
	const ptrSize = unsafe.Sizeof(uintptr(0))
	if uint64(numIn) > uint64(math.MaxInt)/uint64(ptrSize) || uint64(numOut) > uint64(math.MaxInt)/uint64(ptrSize) {
		return uintptr(StatusErrorInvalidArgument)
	}
	nIn := int(numIn)
	nOut := int(numOut)

	inputs := make([]*TensorBuffer, nIn)
	if nIn > 0 {
		if inPtr == 0 {
			return uintptr(StatusErrorInvalidArgument)
		}
		handles := unsafe.Slice((*uintptr)(capi.AddrToPointer(inPtr)), nIn)
		for i, h := range handles {
			inputs[i] = &TensorBuffer{syms: entry.syms, handle: h, borrowed: true}
		}
	}
	outputs := make([]*TensorBuffer, nOut)
	if nOut > 0 {
		if outPtr == 0 {
			return uintptr(StatusErrorInvalidArgument)
		}
		handles := unsafe.Slice((*uintptr)(capi.AddrToPointer(outPtr)), nOut)
		for i, h := range handles {
			outputs[i] = &TensorBuffer{syms: entry.syms, handle: h, borrowed: true}
		}
	}
	defer func() {
		for _, b := range inputs {
			if b != nil {
				b.closed.Store(true)
			}
		}
		for _, b := range outputs {
			if b != nil {
				b.closed.Store(true)
			}
		}
	}()
	return uintptr(statusForError(entry.kernel.Run(inputs, outputs)))
}

func customOpDestroyTrampoline(userData uintptr) (ret uintptr) {
	defer func() {
		if recover() != nil {
			ret = uintptr(StatusErrorRuntimeFailure)
		}
	}()
	entry := lookupCustomOp(userData)
	if entry == nil {
		return uintptr(StatusOk)
	}
	return uintptr(statusForError(entry.kernel.Close()))
}

// AddCustomOpKernel registers a Go-backed custom operator kernel for name and
// version on o. The kernel entry stays pinned and registered until both o and
// every CompiledModel created from o are closed.
func (o *Options) AddCustomOpKernel(name string, version int, kernel CustomOpKernel) error {
	if o == nil {
		return ErrClosed
	}
	o.mu.Lock()
	defer o.mu.Unlock()

	if !o.valid() {
		return ErrClosed
	}
	if name == "" {
		return &Error{Op: "AddCustomOpKernel", Sentinel: ErrInvalidArgument, Msg: "custom op name cannot be empty"}
	}
	if version < 1 || version > math.MaxInt32 {
		return &Error{Op: "AddCustomOpKernel", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid custom op version %d", version)}
	}
	if kernel == nil {
		return &Error{Op: "AddCustomOpKernel", Sentinel: ErrInvalidArgument, Msg: "custom op kernel cannot be nil"}
	}

	entry := registerCustomOp(o.syms, name, kernel)

	var callPin runtime.Pinner
	defer callPin.Unpin()

	h := o.handle
	namePtr := unsafe.Pointer(&entry.nameBytes[0])
	ver := int32(version)
	kernelPtr := unsafe.Pointer(&entry.rawKernel)
	id := entry.id

	st, callErr := o.syms.AddCustomOpKernelOption.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &h),
		capi.Ptr(&callPin, &namePtr),
		capi.Ptr(&callPin, &ver),
		capi.Ptr(&callPin, &kernelPtr),
		capi.Ptr(&callPin, &id),
	)
	if err := statusErr("LiteRtAddCustomOpKernelOption", st, callErr); err != nil {
		entry.release()
		return err
	}
	o.customOps = append(o.customOps, entry)
	return nil
}

func (o *Options) retainCustomOpsLocked() []*customOpEntry {
	if o == nil || o.closed.Load() || len(o.customOps) == 0 {
		return nil
	}
	out := make([]*customOpEntry, len(o.customOps))
	for i, e := range o.customOps {
		e.retain()
		out[i] = e
	}
	return out
}
