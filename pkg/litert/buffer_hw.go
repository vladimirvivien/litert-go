package litert

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// DMABufInfo describes a Linux DMA-BUF backing allocation.
type DMABufInfo struct {
	Addr uintptr
	FD   int
}

// GLBufferInfo describes an OpenGL buffer object backing a TensorBuffer.
type GLBufferInfo struct {
	Target uint32
	ID     uint32
	Size   uint64
	Offset uint64
}

// GLTextureInfo describes an OpenGL texture backing a TensorBuffer.
type GLTextureInfo struct {
	Target uint32
	ID     uint32
	Format uint32
	Size   uint64
	Layer  int32
}

func newTrackedBuffer(syms *capi.Symbols, handle uintptr) *TensorBuffer {
	b := &TensorBuffer{syms: syms, handle: handle}
	trackHandle(b)
	return b
}

// NewDMABufBuffer wraps an existing Linux DMA-BUF allocation in a TensorBuffer.
// Passing a null deallocator means callers retain ownership of the DMA-BUF.
// Returns ErrUnsupported on non-Linux platforms.
func NewDMABufBuffer(tensorType TensorType, addr uintptr, fd int, size, offset uint64) (*TensorBuffer, error) {
	if runtime.GOOS != "linux" {
		return nil, &Error{Op: "NewDMABufBuffer", Sentinel: ErrUnsupported, Msg: "DMA-BUF is only supported on Linux"}
	}
	syms, err := ensureInit("")
	if err != nil {
		return nil, err
	}
	return newDMABufBufferWithSymbols(syms, tensorType, addr, fd, size, offset)
}

func newDMABufBufferWithSymbols(syms *capi.Symbols, tensorType TensorType, addr uintptr, fd int, size, offset uint64) (*TensorBuffer, error) {
	if syms == nil {
		return nil, ErrClosed
	}
	if fd < 0 || fd > math.MaxInt32 {
		return nil, &Error{Op: "NewDMABufBuffer", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid DMA-BUF fd %d", fd)}
	}
	if size == 0 {
		return nil, &Error{Op: "NewDMABufBuffer", Sentinel: ErrInvalidArgument, Msg: "DMA-BUF size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewDMABufBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	cFD := int32(fd)
	var dealloc uintptr
	var handle uintptr

	st, callErr := syms.CreateTensorBufferFromDmaBufBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &addr),
		capi.Ptr(&pin, &cFD),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &offset),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromDmaBufBuffer", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(syms, handle), nil
}

// NewWebGPUBuffer wraps a caller-owned WGPUBuffer handle in a TensorBuffer.
// Callers retain ownership of wgpuBuffer and must keep it alive while the
// TensorBuffer (and any duplicates) remain open.
func NewWebGPUBuffer(env *Environment, bufferType BufferType, tensorType TensorType, wgpuBuffer uintptr, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if wgpuBuffer == 0 {
		return nil, &Error{Op: "NewWebGPUBuffer", Sentinel: ErrInvalidArgument, Msg: "wgpuBuffer handle must be non-zero"}
	}
	if size == 0 {
		return nil, &Error{Op: "NewWebGPUBuffer", Sentinel: ErrInvalidArgument, Msg: "buffer size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewWebGPUBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	bt := int32(bufferType)
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromWebGpuBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &bt),
		capi.Ptr(&pin, &wgpuBuffer),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromWebGpuBuffer", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewWebGPUTexture wraps a caller-owned WebGPU texture handle in a TensorBuffer.
func NewWebGPUTexture(env *Environment, tensorType TensorType, wgpuTexture uintptr, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if wgpuTexture == 0 {
		return nil, &Error{Op: "NewWebGPUTexture", Sentinel: ErrInvalidArgument, Msg: "wgpuTexture handle must be non-zero"}
	}
	if size == 0 {
		return nil, &Error{Op: "NewWebGPUTexture", Sentinel: ErrInvalidArgument, Msg: "texture size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewWebGPUTexture", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromWebGpuTexture.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &wgpuTexture),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromWebGpuTexture", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewMetalBuffer wraps a caller-owned Metal buffer handle in a TensorBuffer.
// Returns ErrUnsupported on non-Darwin platforms.
func NewMetalBuffer(env *Environment, bufferType BufferType, tensorType TensorType, metalBuffer uintptr, size uint64) (*TensorBuffer, error) {
	if runtime.GOOS != "darwin" {
		return nil, &Error{Op: "NewMetalBuffer", Sentinel: ErrUnsupported, Msg: "Metal buffers are only supported on Darwin"}
	}
	return newMetalBufferUnchecked(env, bufferType, tensorType, metalBuffer, size)
}

func newMetalBufferUnchecked(env *Environment, bufferType BufferType, tensorType TensorType, metalBuffer uintptr, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if metalBuffer == 0 {
		return nil, &Error{Op: "NewMetalBuffer", Sentinel: ErrInvalidArgument, Msg: "metalBuffer handle must be non-zero"}
	}
	if size == 0 {
		return nil, &Error{Op: "NewMetalBuffer", Sentinel: ErrInvalidArgument, Msg: "buffer size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewMetalBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	bt := int32(bufferType)
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromMetalMemory.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &bt),
		capi.Ptr(&pin, &metalBuffer),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromMetalMemory", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewOpenCLBuffer wraps a caller-owned cl_mem handle in a TensorBuffer.
func NewOpenCLBuffer(env *Environment, bufferType BufferType, tensorType TensorType, clMem uintptr, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if clMem == 0 {
		return nil, &Error{Op: "NewOpenCLBuffer", Sentinel: ErrInvalidArgument, Msg: "cl_mem handle must be non-zero"}
	}
	if size == 0 {
		return nil, &Error{Op: "NewOpenCLBuffer", Sentinel: ErrInvalidArgument, Msg: "buffer size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewOpenCLBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	bt := int32(bufferType)
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromOpenClMemory.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &bt),
		capi.Ptr(&pin, &clMem),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromOpenClMemory", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewGLBuffer wraps an existing OpenGL buffer object in a TensorBuffer.
func NewGLBuffer(env *Environment, tensorType TensorType, target, id uint32, size, offset uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if size == 0 {
		return nil, &Error{Op: "NewGLBuffer", Sentinel: ErrInvalidArgument, Msg: "GL buffer size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewGLBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromGlBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &target),
		capi.Ptr(&pin, &id),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &offset),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromGlBuffer", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewGLTexture wraps an existing OpenGL texture in a TensorBuffer.
func NewGLTexture(env *Environment, tensorType TensorType, target, id, format uint32, size uint64, layer int32) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if size == 0 {
		return nil, &Error{Op: "NewGLTexture", Sentinel: ErrInvalidArgument, Msg: "GL texture size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewGLTexture", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	var dealloc uintptr
	var handle uintptr

	st, callErr := env.syms.CreateTensorBufferFromGlTexture.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &target),
		capi.Ptr(&pin, &id),
		capi.Ptr(&pin, &format),
		capi.Ptr(&pin, &size),
		capi.Ptr(&pin, &layer),
		capi.Ptr(&pin, &dealloc),
		capi.Out(&pin, &handle),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromGlTexture", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, handle), nil
}

// NewCustomHandleBuffer creates a non-owning TensorBuffer view of a vendor or
// custom hardware memory handle returned by CustomHandle().
func NewCustomHandleBuffer(env *Environment, bufferType BufferType, tensorType TensorType, handle uintptr, size uint64) (*TensorBuffer, error) {
	if !env.valid() {
		return nil, ErrClosed
	}
	if !bufferType.IsUserCustom() {
		return nil, &Error{
			Op:       "NewCustomHandleBuffer",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("buffer type %s is not in custom range [%d, %d]", bufferType, BufferUserCustom, BufferUserCustomEnd),
		}
	}
	if handle == 0 {
		return nil, &Error{Op: "NewCustomHandleBuffer", Sentinel: ErrInvalidArgument, Msg: "custom handle must be non-zero"}
	}
	if size == 0 {
		return nil, &Error{Op: "NewCustomHandleBuffer", Sentinel: ErrInvalidArgument, Msg: "buffer size must be positive"}
	}
	rawType, err := encodeRankedTensorTypeForBuffer("NewCustomHandleBuffer", tensorType)
	if err != nil {
		return nil, err
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&rawType[0])
	rawPtr := unsafe.Pointer(&rawType[0])
	e := env.handle
	bt := int32(bufferType)
	var out uintptr

	st, callErr := env.syms.CreateTensorBufferFromCustomHandle.CallStatus(
		&pin,
		capi.Ptr(&pin, &e),
		capi.Ptr(&pin, &rawPtr),
		capi.Ptr(&pin, &bt),
		capi.Ptr(&pin, &handle),
		capi.Ptr(&pin, &size),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtCreateTensorBufferFromCustomHandle", st, callErr); err != nil {
		return nil, err
	}
	return newTrackedBuffer(env.syms, out), nil
}

func (b *TensorBuffer) queryUintptr(fn *capi.LazyFun, op string) (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var out uintptr
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr(op, st, callErr); err != nil {
		return 0, err
	}
	return out, nil
}

// HostMemoryAddr returns the backing host memory address if b is host-backed.
func (b *TensorBuffer) HostMemoryAddr() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.queryUintptr(b.syms.GetTensorBufferHostMemory, "LiteRtGetTensorBufferHostMemory")
}

// Offset returns the byte offset of b within its underlying hardware allocation.
func (b *TensorBuffer) Offset() (uint64, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var out uint64
	st, callErr := b.syms.GetTensorBufferOffset.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &out))
	if err := statusErr("LiteRtGetTensorBufferOffset", st, callErr); err != nil {
		return 0, err
	}
	return out, nil
}

// DMABuf returns the DMA-BUF address and file descriptor backing b.
// Returns ErrUnsupported on non-Linux platforms.
func (b *TensorBuffer) DMABuf() (DMABufInfo, error) {
	if !b.valid() {
		return DMABufInfo{}, ErrClosed
	}
	if runtime.GOOS != "linux" {
		return DMABufInfo{}, &Error{Op: "TensorBuffer.DMABuf", Sentinel: ErrUnsupported, Msg: "DMA-BUF is only supported on Linux"}
	}
	return b.dmaBufUnchecked()
}

func (b *TensorBuffer) dmaBufUnchecked() (DMABufInfo, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var addr uintptr
	var fd int32
	st, callErr := b.syms.GetTensorBufferDmaBufBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &addr),
		capi.Out(&pin, &fd),
	)
	if err := statusErr("LiteRtGetTensorBufferDmaBufBuffer", st, callErr); err != nil {
		return DMABufInfo{}, err
	}
	return DMABufInfo{Addr: addr, FD: int(fd)}, nil
}

// WebGPUBuffer returns the underlying WebGPU buffer handle backing b.
func (b *TensorBuffer) WebGPUBuffer() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.queryUintptr(b.syms.GetTensorBufferWebGpuBuffer, "LiteRtGetTensorBufferWebGpuBuffer")
}

// MetalMemory returns the underlying Metal buffer handle backing b.
// Returns ErrUnsupported on non-Darwin platforms.
func (b *TensorBuffer) MetalMemory() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	if runtime.GOOS != "darwin" {
		return 0, &Error{Op: "TensorBuffer.MetalMemory", Sentinel: ErrUnsupported, Msg: "Metal buffers are only supported on Darwin"}
	}
	return b.queryUintptr(b.syms.GetTensorBufferMetalMemory, "LiteRtGetTensorBufferMetalMemory")
}

// OpenCLMemory returns the underlying cl_mem handle backing b.
func (b *TensorBuffer) OpenCLMemory() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.queryUintptr(b.syms.GetTensorBufferOpenClMemory, "LiteRtGetTensorBufferOpenClMemory")
}

// GLBuffer returns the OpenGL buffer descriptor backing b.
func (b *TensorBuffer) GLBuffer() (GLBufferInfo, error) {
	if !b.valid() {
		return GLBufferInfo{}, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var info GLBufferInfo
	st, callErr := b.syms.GetTensorBufferGlBuffer.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &info.Target),
		capi.Out(&pin, &info.ID),
		capi.Out(&pin, &info.Size),
		capi.Out(&pin, &info.Offset),
	)
	if err := statusErr("LiteRtGetTensorBufferGlBuffer", st, callErr); err != nil {
		return GLBufferInfo{}, err
	}
	return info, nil
}

// GLTexture returns the OpenGL texture descriptor backing b.
func (b *TensorBuffer) GLTexture() (GLTextureInfo, error) {
	if !b.valid() {
		return GLTextureInfo{}, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := b.handle
	var info GLTextureInfo
	st, callErr := b.syms.GetTensorBufferGlTexture.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &info.Target),
		capi.Out(&pin, &info.ID),
		capi.Out(&pin, &info.Format),
		capi.Out(&pin, &info.Size),
		capi.Out(&pin, &info.Layer),
	)
	if err := statusErr("LiteRtGetTensorBufferGlTexture", st, callErr); err != nil {
		return GLTextureInfo{}, err
	}
	return info, nil
}

// VulkanMemory returns the underlying Vulkan device memory handle backing b.
func (b *TensorBuffer) VulkanMemory() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.queryUintptr(b.syms.GetTensorBufferVulkanMemory, "LiteRtGetTensorBufferVulkanMemory")
}

// CustomHandle returns the custom/vendor hardware memory handle backing b.
func (b *TensorBuffer) CustomHandle() (uintptr, error) {
	if !b.valid() {
		return 0, ErrClosed
	}
	return b.queryUintptr(b.syms.GetTensorBufferCustomTensorBufferHandle, "LiteRtGetTensorBufferCustomTensorBufferHandle")
}
