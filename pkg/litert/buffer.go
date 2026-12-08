package litert

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// HostMemoryAlignment is LITERT_HOST_MEMORY_BUFFER_ALIGNMENT (64 bytes).
const HostMemoryAlignment = 64

// AllocAlignedBytes allocates a byte slice of length n whose first element is
// aligned to HostMemoryAlignment (64 bytes) for zero-copy host TensorBuffers.
func AllocAlignedBytes(n int) []byte {
	if n <= 0 || n > math.MaxInt-(HostMemoryAlignment-1) {
		return nil
	}
	raw := make([]byte, n+HostMemoryAlignment-1)
	addr := uintptr(unsafe.Pointer(&raw[0]))
	rem := int(addr % HostMemoryAlignment)
	off := 0
	if rem != 0 {
		off = HostMemoryAlignment - rem
	}
	return raw[off : off+n : off+n]
}

type pinnedHostRef struct {
	refs atomic.Int32
	pin  runtime.Pinner
	data []byte
}

func newPinnedHostRef(data []byte) *pinnedHostRef {
	ref := &pinnedHostRef{data: data}
	ref.refs.Store(1)
	ref.pin.Pin(&ref.data[0])
	return ref
}

func (r *pinnedHostRef) retain() {
	r.refs.Add(1)
}

func (r *pinnedHostRef) release() {
	if r == nil {
		return
	}
	if r.refs.Add(-1) == 0 {
		r.pin.Unpin()
		r.data = nil
	}
}

// TensorBuffer owns a native LiteRtTensorBuffer handle.
type TensorBuffer struct {
	syms     *capi.Symbols
	handle   uintptr
	hostRef  *pinnedHostRef
	closed   atomic.Bool
	eventGen atomic.Uint64

	metaReady  atomic.Bool
	metaOnce   sync.Once
	metaErr    error
	cachedType TensorType
	packedSize uint64

	lockMu     sync.Mutex
	lockPinned bool
	lockPin    runtime.Pinner
	lockAddr   unsafe.Pointer
	lockArgs   [3]uintptr
	unlockArgs [1]uintptr
}

func encodeRankedTensorTypeForBuffer(op string, tt TensorType) ([]byte, error) {
	if tt.Unranked {
		return nil, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      "cannot create tensor buffer with unranked tensor type",
		}
	}
	rawType, err := capi.EncodeRankedTensorTypeLayout(int32(tt.ElementType), capi.Layout{
		Rank:       len(tt.Shape),
		HasStrides: tt.HasStrides,
		Dimensions: tt.Shape,
		Strides:    tt.Strides,
	})
	if err != nil {
		return nil, &Error{Op: op, Sentinel: ErrInvalidArgument, Cause: err}
	}
	return rawType, nil
}

// NewManagedBuffer allocates a LiteRT-managed tensor buffer of bufferType,
// tensorType, and byte size.
func NewManagedBuffer(env *Environment, bufferType BufferType, tensorType TensorType, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewManagedBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	e := env.handle
	bt := int32(bufferType)
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	sz := size
	var handle uintptr

	st, callErr := env.syms.CreateManagedTensorBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &bt),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &sz),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateManagedTensorBuffer", st, callErr); err != nil {
		return nil, err
	}
	b := &TensorBuffer{syms: env.syms, handle: handle}
	trackHandle(b)
	return b, nil
}

// NewBufferFromRequirements allocates an alignment-aware managed tensor buffer
// matching compiled-model BufferRequirements.
func NewBufferFromRequirements(env *Environment, tensorType TensorType, reqs BufferRequirements) (*TensorBuffer, error) {
	bt := BufferHostMemory
	if len(reqs.SupportedTypes) > 0 {
		bt = reqs.SupportedTypes[0]
	}
	size := reqs.BufferSize
	if reqs.Alignment > 1 {
		if rem := size % reqs.Alignment; rem != 0 {
			pad := reqs.Alignment - rem
			if size > math.MaxUint64-pad {
				return nil, &Error{
					Op:       "NewBufferFromRequirements",
					Sentinel: ErrInvalidArgument,
					Msg:      fmt.Sprintf("aligned buffer size overflows uint64 (size=%d, alignment=%d)", size, reqs.Alignment),
				}
			}
			size += pad
		}
	}
	return NewManagedBuffer(env, bt, tensorType, size)
}

// NewHostBuffer wraps an existing 64-byte-aligned Go byte slice in a zero-copy
// host-memory TensorBuffer. The slice remains pinned until the TensorBuffer (and
// any duplicates) are closed.
func NewHostBuffer(tensorType TensorType, data []byte) (*TensorBuffer, error) {
	syms, err := ensureInit("")
	if err != nil {
		return nil, err
	}
	return newHostBufferWithSymbols(syms, tensorType, data)
}

func newHostBufferWithSymbols(syms *capi.Symbols, tensorType TensorType, data []byte) (*TensorBuffer, error) {
	if syms == nil {
		return nil, &Error{Op: "NewHostBuffer", Sentinel: ErrClosed}
	}
	if len(data) == 0 {
		return nil, &Error{Op: "NewHostBuffer", Sentinel: ErrInvalidArgument, Msg: "empty host buffer"}
	}
	if uintptr(unsafe.Pointer(&data[0]))%HostMemoryAlignment != 0 {
		return nil, &Error{
			Op:       "NewHostBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("host buffer must be %d-byte aligned (use AllocAlignedBytes)", HostMemoryAlignment),
		}
	}

	rawType, err := encodeRankedTensorTypeForBuffer("NewHostBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	hostRef := newPinnedHostRef(data)
	var callPin runtime.Pinner
	defer callPin.Unpin()

	callPin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	dataPtr := unsafe.Pointer(&data[0])
	sz := uint64(len(data))
	var dealloc uintptr
	var handle uintptr

	st, callErr := syms.CreateTensorBufferFromHostMemory.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &rawPtr),
		capi.Ptr(&callPin, &dataPtr),
		capi.Ptr(&callPin, &sz),
		capi.Ptr(&callPin, &dealloc),
		capi.Out(&callPin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromHostMemory", st, callErr); err != nil {
		hostRef.release()
		return nil, err
	}
	b := &TensorBuffer{syms: syms, handle: handle, hostRef: hostRef}
	trackHandle(b)
	return b, nil
}

// Duplicate increments the native tensor buffer reference count and returns an
// independently closable TensorBuffer sharing the underlying storage.
func (b *TensorBuffer) Duplicate() (*TensorBuffer, error) {
	if b == nil {
		return nil, ErrClosed
	}
	b.lockMu.Lock()
	if b.closed.Load() || b.handle == 0 || b.syms == nil {
		b.lockMu.Unlock()
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	h := b.handle
	st, callErr := b.syms.DuplicateTensorBuffer.CallStatus(&pin, capi.Ptr(&pin, &h))
	pin.Unpin()
	if err := statusErr("LiteRtDuplicateTensorBuffer", st, callErr); err != nil {
		b.lockMu.Unlock()
		return nil, err
	}
	hostRef := b.hostRef
	if hostRef != nil {
		hostRef.retain()
	}
	syms := b.syms
	b.lockMu.Unlock()

	dup := &TensorBuffer{
		syms:    syms,
		handle:  h,
		hostRef: hostRef,
	}
	if b.metaReady.Load() && b.metaErr == nil && !b.isMutableMeta() {
		dup.cachedType = cloneTensorType(b.cachedType)
		dup.packedSize = b.packedSize
		dup.metaReady.Store(true)
	}
	trackHandle(dup)
	return dup, nil
}

// Close destroys the native tensor buffer reference and releases any host pin.
func (b *TensorBuffer) Close() error {
	if b == nil {
		return nil
	}
	b.lockMu.Lock()
	if b.closed.Swap(true) {
		b.lockMu.Unlock()
		return nil
	}
	b.eventGen.Add(1)
	h := b.handle
	syms := b.syms
	hostRef := b.hostRef
	b.hostRef = nil
	b.lockAddr = nil
	if b.lockPinned {
		b.lockPin.Unpin()
		b.lockPinned = false
	}
	b.lockMu.Unlock()

	untrackHandle(b)

	var err error
	if h != 0 && syms != nil {
		var pin runtime.Pinner
		hh := h
		err = statusErr("LiteRtDestroyTensorBuffer", 0, syms.DestroyTensorBuffer.CallVoid(capi.Ptr(&pin, &hh)))
		pin.Unpin()
	}
	hostRef.release()
	return err
}

func cloneTensorType(tt TensorType) TensorType {
	tt.Shape = tt.Shape.Clone()
	tt.Strides = slices.Clone(tt.Strides)
	return tt
}

func (b *TensorBuffer) isMutableMeta() bool {
	return b.cachedType.ElementType == ElementString || b.cachedType.IsDynamic()
}

func (b *TensorBuffer) ensureMeta() error {
	if !b.valid() {
		return ErrClosed
	}
	if b.metaReady.Load() {
		return b.metaErr
	}
	b.metaOnce.Do(func() {
		tt, packed, err := b.fetchMeta()
		b.cachedType = tt
		b.packedSize = packed
		b.metaErr = err
		b.metaReady.Store(true)
	})
	return b.metaErr
}

func (b *TensorBuffer) liveMeta() (TensorType, uint64, error) {
	if err := b.ensureMeta(); err != nil {
		return TensorType{}, 0, err
	}
	if !b.isMutableMeta() {
		return b.cachedType, b.packedSize, nil
	}
	return b.fetchMeta()
}

func (b *TensorBuffer) fetchMeta() (TensorType, uint64, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	raw := make([]byte, capi.RankedTensorTypeSize)
	pin.Pin(&raw[0])
	rawPtr := unsafe.Pointer(&raw[0])

	st, callErr := b.syms.GetTensorBufferTensorType.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Ptr(&pin, &rawPtr))
	if err := statusErr("LiteRtGetTensorBufferTensorType", st, callErr); err != nil {
		return TensorType{}, 0, err
	}
	elem, layout, decErr := capi.DecodeRankedTensorType(raw)
	if decErr != nil {
		return TensorType{}, 0, &Error{Op: "DecodeRankedTensorType", Sentinel: ErrInvalidArgument, Cause: decErr}
	}
	packed, pErr := b.querySize(b.syms.GetTensorBufferPackedSize, "LiteRtGetTensorBufferPackedSize")
	if pErr != nil {
		return TensorType{}, 0, pErr
	}
	tt := TensorType{
		ElementType: ElementType(elem),
		Shape:       tensor.Shape(layout.Dimensions),
		HasStrides:  layout.HasStrides,
		Strides:     layout.Strides,
	}
	return tt, packed, nil
}

// Type returns the underlying BufferType.
func (b *TensorBuffer) Type() (BufferType, error) {
	if !b.valid() {
		return BufferUnknown, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var bt int32
	st, callErr := b.syms.GetTensorBufferType.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &bt))
	if err := statusErr("LiteRtGetTensorBufferType", st, callErr); err != nil {
		return BufferUnknown, err
	}
	return BufferType(bt), nil
}

// TensorType returns the ranked tensor type stored on the buffer.
func (b *TensorBuffer) TensorType() (TensorType, error) {
	tt, _, err := b.liveMeta()
	if err != nil {
		return TensorType{}, err
	}
	return cloneTensorType(tt), nil
}

// Size returns the underlying hardware buffer allocation size in bytes.
func (b *TensorBuffer) Size() (uint64, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.querySize(b.syms.GetTensorBufferSize, "LiteRtGetTensorBufferSize")
}

// PackedSize returns the packed payload size in bytes used for host read/write.
func (b *TensorBuffer) PackedSize() (uint64, error) {
	_, packed, err := b.liveMeta()
	if err != nil {
		return 0, err
	}
	return packed, nil
}

func (b *TensorBuffer) valid() bool {
	return b != nil && !b.closed.Load() && b.handle != 0 && b.syms != nil
}

func (b *TensorBuffer) querySize(fn *capi.LazyFun, op string) (uint64, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var sz uint64
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &sz))
	if err := statusErr(op, st, callErr); err != nil {
		return 0, err
	}
	return sz, nil
}

func (b *TensorBuffer) initLockSlotsLocked() {
	if b.lockPinned {
		return
	}
	b.lockPin.Pin(&b.lockAddr)
	b.lockArgs[0] = b.handle
	b.lockArgs[1] = uintptr(unsafe.Pointer(&b.lockAddr))
	b.unlockArgs[0] = b.handle
	b.lockPinned = true
}

// Lock maps the buffer into host memory for reading or writing until Unlock.
func (b *TensorBuffer) Lock(mode LockMode) (unsafe.Pointer, error) {
	if b == nil {
		return nil, ErrClosed
	}
	if b.syms != nil {
		if fnAddr := b.syms.LockTensorBuffer.SyscallAddr(); fnAddr != 0 {
			return b.lockFast(fnAddr, mode)
		}
	}
	return b.lockSlow(mode)
}

func (b *TensorBuffer) lockFast(fnAddr uintptr, mode LockMode) (unsafe.Pointer, error) {
	b.lockMu.Lock()
	if b.closed.Load() || b.handle == 0 || b.syms == nil {
		b.lockMu.Unlock()
		return nil, ErrClosed
	}
	if !b.lockPinned {
		b.initLockSlotsLocked()
	}
	b.lockArgs[2] = uintptr(mode)
	st := capi.CallStatusAddr(fnAddr, b.lockArgs[:])
	addr := b.lockAddr
	b.lockAddr = nil
	b.lockMu.Unlock()
	if err := statusErr("LiteRtLockTensorBuffer", st, nil); err != nil {
		return nil, err
	}
	if addr == nil {
		_ = b.Unlock()
		return nil, &Error{Op: "LiteRtLockTensorBuffer", Sentinel: ErrRuntimeFailure, Msg: "null mapped address"}
	}
	return addr, nil
}

func (b *TensorBuffer) lockSlow(mode LockMode) (unsafe.Pointer, error) {
	if !b.valid() {
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	m := int32(mode)
	var addr unsafe.Pointer
	st, callErr := b.syms.LockTensorBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &addr),
		capi.Ptr(&pin, &m),
	)
	if err := statusErr("LiteRtLockTensorBuffer", st, callErr); err != nil {
		return nil, err
	}
	if addr == nil {
		_ = b.Unlock()
		return nil, &Error{Op: "LiteRtLockTensorBuffer", Sentinel: ErrRuntimeFailure, Msg: "null mapped address"}
	}
	return addr, nil
}

// Unlock unmaps a previously locked buffer.
func (b *TensorBuffer) Unlock() error {
	if b == nil {
		return ErrClosed
	}
	if b.syms != nil {
		if fnAddr := b.syms.UnlockTensorBuffer.SyscallAddr(); fnAddr != 0 {
			return b.unlockFast(fnAddr)
		}
	}
	return b.unlockSlow()
}

func (b *TensorBuffer) unlockFast(fnAddr uintptr) error {
	b.lockMu.Lock()
	if b.closed.Load() || b.handle == 0 || b.syms == nil {
		b.lockMu.Unlock()
		return ErrClosed
	}
	if !b.lockPinned {
		b.initLockSlotsLocked()
	}
	st := capi.CallStatusAddr(fnAddr, b.unlockArgs[:])
	b.lockMu.Unlock()
	return statusErr("LiteRtUnlockTensorBuffer", st, nil)
}

func (b *TensorBuffer) unlockSlow() error {
	if !b.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	st, callErr := b.syms.UnlockTensorBuffer.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr("LiteRtUnlockTensorBuffer", st, callErr)
}

// ViewBytesRead maps b read-only and invokes fn with a capacity-clamped byte slice
// pointing directly into native buffer storage. Callers must not retain the slice
// after fn returns.
func (b *TensorBuffer) ViewBytesRead(fn func(data []byte) error) error {
	return b.viewBytes("ViewBytesRead", LockRead, fn)
}

// ViewBytesWrite maps b for writing and invokes fn with a capacity-clamped byte slice
// pointing directly into native buffer storage. Callers must not retain the slice
// after fn returns.
func (b *TensorBuffer) ViewBytesWrite(fn func(dst []byte) error) error {
	return b.viewBytes("ViewBytesWrite", LockWrite, fn)
}

func (b *TensorBuffer) viewBytes(op string, mode LockMode, fn func([]byte) error) (err error) {
	if !b.valid() {
		return ErrClosed
	}
	if fn == nil {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "nil view callback"}
	}
	_, packed, metaErr := b.liveMeta()
	if metaErr != nil {
		return metaErr
	}
	if packed == 0 {
		return fn(nil)
	}
	if packed > math.MaxInt {
		return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("packed size %d overflows int", packed)}
	}
	addr, lockErr := b.Lock(mode)
	if lockErr != nil {
		return lockErr
	}
	defer func() {
		if uErr := b.Unlock(); uErr != nil {
			err = errors.Join(err, uErr)
		}
	}()
	n := int(packed)
	return fn(unsafe.Slice((*byte)(addr), n)[:n:n])
}

// WriteBytes copies src into the buffer's packed host view.
func (b *TensorBuffer) WriteBytes(src []byte) error {
	if !b.valid() {
		return ErrClosed
	}
	if len(src) == 0 {
		return nil
	}
	packed, err := b.PackedSize()
	if err != nil {
		return err
	}
	if uint64(len(src)) > packed {
		return &Error{
			Op:       "WriteBytes",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input length %d exceeds buffer packed size %d", len(src), packed),
		}
	}
	addr, err := b.Lock(LockWrite)
	if err != nil {
		return err
	}
	copy(unsafe.Slice((*byte)(addr), len(src)), src)
	return b.Unlock()
}

// ReadBytes copies bytes from the buffer's packed host view into dst.
func (b *TensorBuffer) ReadBytes(dst []byte) error {
	if !b.valid() {
		return ErrClosed
	}
	if len(dst) == 0 {
		return nil
	}
	packed, err := b.PackedSize()
	if err != nil {
		return err
	}
	if uint64(len(dst)) > packed {
		return &Error{
			Op:       "ReadBytes",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("destination length %d exceeds buffer packed size %d", len(dst), packed),
		}
	}
	addr, err := b.Lock(LockRead)
	if err != nil {
		return err
	}
	copy(dst, unsafe.Slice((*byte)(addr), len(dst)))
	return b.Unlock()
}

// ReadAllBytes reads the entire packed tensor payload into a new byte slice.
func (b *TensorBuffer) ReadAllBytes() ([]byte, error) {
	packed, err := b.PackedSize()
	if err != nil {
		return nil, err
	}
	if packed > math.MaxInt {
		return nil, &Error{
			Op:       "ReadAllBytes",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("packed size %d overflows int", packed),
		}
	}
	out := make([]byte, int(packed))
	if err := b.ReadBytes(out); err != nil {
		return nil, err
	}
	return out, nil
}

// Clear zeroes the buffer contents through the runtime.
func (b *TensorBuffer) Clear() error {
	if !b.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	st, callErr := b.syms.ClearTensorBuffer.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr("LiteRtClearTensorBuffer", st, callErr)
}

// HasEvent reports whether an asynchronous run attached a synchronization event.
func (b *TensorBuffer) HasEvent() (bool, error) {
	if !b.valid() {
		return false, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var has byte
	st, callErr := b.syms.HasTensorBufferEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &has))
	if err := statusErr("LiteRtHasTensorBufferEvent", st, callErr); err != nil {
		return false, err
	}
	return has != 0, nil
}

// Event returns the synchronization event attached to the buffer, or nil when
// none is attached. The returned Event is owned by the buffer and must not be
// closed independently.
func (b *TensorBuffer) Event() (*Event, error) {
	if !b.valid() {
		return nil, ErrClosed
	}
	gen := b.eventGen.Load()
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var evHandle uintptr
	st, callErr := b.syms.GetTensorBufferEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &evHandle))
	if err := statusErr("LiteRtGetTensorBufferEvent", st, callErr); err != nil {
		return nil, err
	}
	if evHandle == 0 {
		return nil, nil
	}
	return &Event{syms: b.syms, handle: evHandle, buf: b, eventGen: gen}, nil
}

// ClearEvent detaches any synchronization event attached to the buffer.
func (b *TensorBuffer) ClearEvent() error {
	if !b.valid() {
		return ErrClosed
	}
	b.eventGen.Add(1)
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	st, callErr := b.syms.ClearTensorBufferEvent.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr("LiteRtClearTensorBufferEvent", st, callErr)
}

// Wait blocks until any attached synchronization event signals or timeout
// expires (pass a negative duration to wait indefinitely).
func (b *TensorBuffer) Wait(timeout time.Duration) error {
	has, err := b.HasEvent()
	if err != nil || !has {
		return err
	}
	ev, err := b.Event()
	if err != nil || ev == nil {
		return err
	}
	return ev.Wait(timeout)
}

// Event wraps a LiteRtEvent synchronization primitive borrowed from a TensorBuffer.
type Event struct {
	syms     *capi.Symbols
	handle   uintptr
	buf      *TensorBuffer
	eventGen uint64
}

func (e *Event) valid() bool {
	if e == nil || e.handle == 0 || e.syms == nil {
		return false
	}
	if e.buf != nil && (!e.buf.valid() || e.buf.eventGen.Load() != e.eventGen) {
		return false
	}
	return true
}

// Wait blocks until the event signals or timeout elapses (< 0 waits forever).
func (e *Event) Wait(timeout time.Duration) error {
	if !e.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	ms := int64(-1)
	if timeout >= 0 {
		ms = timeout.Milliseconds()
		if timeout > 0 && ms == 0 {
			ms = 1
		}
	}
	st, callErr := e.syms.WaitEvent.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Ptr(&pin, &ms))
	return statusErr("LiteRtWaitEvent", st, callErr)
}

// IsSignaled reports whether the event has already signaled.
func (e *Event) IsSignaled() (bool, error) {
	if !e.valid() {
		return false, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var sig byte
	st, callErr := e.syms.IsEventSignaled.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &sig))
	if err := statusErr("LiteRtIsEventSignaled", st, callErr); err != nil {
		return false, err
	}
	return sig != 0, nil
}
