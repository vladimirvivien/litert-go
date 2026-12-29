package litert

import (
	"encoding/binary"
	"errors"
	"runtime"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestEnvPtrOptionSerialization(t *testing.T) {
	opt := EnvPtrOption(EnvWebGPUDevice, 0xCAFEBABE)
	if opt.Kind != EnvKindPtr || opt.Tag != EnvWebGPUDevice || opt.PtrVal != 0xCAFEBABE {
		t.Fatalf("unexpected EnvPtrOption: %+v", opt)
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	vals, _, err := serializeEnvOptions(&pin, []EnvOption{opt})
	if err != nil {
		t.Fatalf("serializeEnvOptions: %v", err)
	}
	raw, err := capi.EncodeEnvOptions(vals)
	if err != nil {
		t.Fatalf("EncodeEnvOptions: %v", err)
	}
	if got := int32(binary.LittleEndian.Uint32(raw[0:4])); got != int32(EnvWebGPUDevice) {
		t.Fatalf("tag = %d, want %d", got, EnvWebGPUDevice)
	}
	if got := int32(binary.LittleEndian.Uint32(raw[8:12])); got != capi.AnyTypeVoidPtr {
		t.Fatalf("anyType = %d, want %d", got, capi.AnyTypeVoidPtr)
	}
	if got := binary.LittleEndian.Uint64(raw[16:24]); got != 0xCAFEBABE {
		t.Fatalf("ptr = %#x, want 0xCAFEBABE", got)
	}
}

func newFakeHWBufferSymbols(t *testing.T) *capi.Symbols {
	t.Helper()
	nextHandle := uintptr(0x900)
	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cb uintptr
		switch name {
		case "LiteRtCreateTensorBufferFromDmaBufBuffer":
			cb = purego.NewCallback(func(_, _ uintptr, _ int32, _, _, _ uintptr, out unsafe.Pointer) uintptr {
				nextHandle++
				*(*uintptr)(out) = nextHandle
				return 0
			})
		case "LiteRtGetTensorBufferDmaBufBuffer":
			cb = purego.NewCallback(func(_ uintptr, addrOut, fdOut unsafe.Pointer) uintptr {
				*(*uintptr)(addrOut) = 0x1111
				*(*int32)(fdOut) = 9
				return 0
			})
		case "LiteRtCreateTensorBufferFromWebGpuBuffer",
			"LiteRtCreateTensorBufferFromMetalMemory",
			"LiteRtCreateTensorBufferFromOpenClMemory":
			cb = purego.NewCallback(func(_, _ uintptr, _ int32, _, _, _ uintptr, out unsafe.Pointer) uintptr {
				nextHandle++
				*(*uintptr)(out) = nextHandle
				return 0
			})
		case "LiteRtCreateTensorBufferFromWebGpuTexture",
			"LiteRtCreateTensorBufferFromCustomHandle":
			cb = purego.NewCallback(func(_, _ uintptr, _ uintptr, _ uintptr, _ uintptr, out unsafe.Pointer) uintptr {
				nextHandle++
				*(*uintptr)(out) = nextHandle
				return 0
			})
		case "LiteRtCreateTensorBufferFromGlBuffer":
			cb = purego.NewCallback(func(_, _ uintptr, _, _ uint32, _, _, _ uintptr, out unsafe.Pointer) uintptr {
				nextHandle++
				*(*uintptr)(out) = nextHandle
				return 0
			})
		case "LiteRtCreateTensorBufferFromGlTexture":
			cb = purego.NewCallback(func(_, _ uintptr, _, _, _ uint32, _ uintptr, _ int32, _ uintptr, out unsafe.Pointer) uintptr {
				nextHandle++
				*(*uintptr)(out) = nextHandle
				return 0
			})
		case "LiteRtGetTensorBufferHostMemory":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x2222
				return 0
			})
		case "LiteRtGetTensorBufferOffset":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uint64)(out) = 64
				return 0
			})
		case "LiteRtGetTensorBufferWebGpuBuffer":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x3333
				return 0
			})
		case "LiteRtGetTensorBufferMetalMemory":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x4444
				return 0
			})
		case "LiteRtGetTensorBufferOpenClMemory":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x5555
				return 0
			})
		case "LiteRtGetTensorBufferGlBuffer":
			cb = purego.NewCallback(func(_ uintptr, tgt, id, sz, off unsafe.Pointer) uintptr {
				*(*uint32)(tgt) = 0x8892
				*(*uint32)(id) = 7
				*(*uint64)(sz) = 256
				*(*uint64)(off) = 16
				return 0
			})
		case "LiteRtGetTensorBufferGlTexture":
			cb = purego.NewCallback(func(_ uintptr, tgt, id, fmtOut, sz, layer unsafe.Pointer) uintptr {
				*(*uint32)(tgt) = 0x0DE1
				*(*uint32)(id) = 8
				*(*uint32)(fmtOut) = 0x8814
				*(*uint64)(sz) = 512
				*(*int32)(layer) = 2
				return 0
			})
		case "LiteRtGetTensorBufferVulkanMemory":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x6666
				return 0
			})
		case "LiteRtGetTensorBufferCustomTensorBufferHandle":
			cb = purego.NewCallback(func(_ uintptr, out unsafe.Pointer) uintptr {
				*(*uintptr)(out) = 0x7777
				return 0
			})
		case "LiteRtDestroyTensorBuffer":
			cb = purego.NewCallback(func(_ uintptr) uintptr {
				return 0
			})
		default:
			return ffi.Fun{}, errors.New("unexpected symbol: " + name)
		}
		return capi.PrepAddr(name, cb, ret, args...)
	}
	return capi.NewSymbols(prep)
}

func TestExternalHWBufferConstructorsAndGetters(t *testing.T) {
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	syms := newFakeHWBufferSymbols(t)
	env := &Environment{syms: syms, handle: 1}
	tt := TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{1, 4}}

	// Nil / validation guards.
	var nilEnv *Environment
	var nilBuf *TensorBuffer
	if _, err := NewWebGPUBuffer(nilEnv, BufferWebGPUBuffer, tt, 1, 16); !errors.Is(err, ErrClosed) {
		t.Fatalf("NewWebGPUBuffer(nilEnv) = %v, want ErrClosed", err)
	}
	if _, err := NewWebGPUBuffer(env, BufferWebGPUBuffer, tt, 0, 16); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewWebGPUBuffer(0) = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewCustomHandleBuffer(env, BufferHostMemory, tt, 1, 16); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("NewCustomHandleBuffer(host) = %v, want ErrInvalidArgument", err)
	}
	if _, err := nilBuf.HostMemoryAddr(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilBuf.HostMemoryAddr = %v, want ErrClosed", err)
	}
	if _, err := nilBuf.Offset(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilBuf.Offset = %v, want ErrClosed", err)
	}
	if err := CopyBuffer(nilBuf, nilBuf); !errors.Is(err, ErrClosed) {
		t.Fatalf("CopyBuffer(nil) = %v, want ErrClosed", err)
	}
	if _, err := nilBuf.CloneTo(env, BufferHostMemory); !errors.Is(err, ErrClosed) {
		t.Fatalf("nilBuf.CloneTo = %v, want ErrClosed", err)
	}

	// Platform guards.
	if runtime.GOOS != "linux" {
		if _, err := NewDMABufBuffer(tt, 0x100, 5, 16, 0); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("non-Linux NewDMABufBuffer = %v, want ErrUnsupported", err)
		}
		tmp := &TensorBuffer{syms: syms, handle: 0x10}
		if _, err := tmp.DMABuf(); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("non-Linux DMABuf = %v, want ErrUnsupported", err)
		}
	}
	if runtime.GOOS != "darwin" {
		if _, err := NewMetalBuffer(env, BufferMetalBuffer, tt, 0x100, 16); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("non-Darwin NewMetalBuffer = %v, want ErrUnsupported", err)
		}
		tmp := &TensorBuffer{syms: syms, handle: 0x10}
		if _, err := tmp.MetalMemory(); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("non-Darwin MetalMemory = %v, want ErrUnsupported", err)
		}
	}

	// Exercise unchecked DMA-BUF & Metal paths plus all cross-platform APIs.
	dma, err := newDMABufBufferWithSymbols(syms, tt, 0x1111, 9, 16, 0)
	if err != nil {
		t.Fatalf("newDMABufBufferWithSymbols: %v", err)
	}
	dmaInfo, dErr := dma.dmaBufUnchecked()
	if dErr != nil || dmaInfo.Addr != 0x1111 || dmaInfo.FD != 9 {
		t.Fatalf("dmaBufUnchecked = (%+v, %v)", dmaInfo, dErr)
	}
	_ = dma.Close()

	wgpu, err := NewWebGPUBuffer(env, BufferWebGPUBuffer, tt, 0x3333, 16)
	if err != nil {
		t.Fatalf("NewWebGPUBuffer: %v", err)
	}
	if got, gErr := wgpu.WebGPUBuffer(); gErr != nil || got != 0x3333 {
		t.Fatalf("WebGPUBuffer = (%#x, %v)", got, gErr)
	}
	_ = wgpu.Close()

	wgpuTex, err := NewWebGPUTexture(env, tt, 0x3334, 16)
	if err != nil {
		t.Fatalf("NewWebGPUTexture: %v", err)
	}
	_ = wgpuTex.Close()

	mtl, err := newMetalBufferUnchecked(env, BufferMetalBuffer, tt, 0x4444, 16)
	if err != nil {
		t.Fatalf("newMetalBufferUnchecked: %v", err)
	}
	_ = mtl.Close()

	cl, err := NewOpenCLBuffer(env, BufferOpenCLBuffer, tt, 0x5555, 16)
	if err != nil {
		t.Fatalf("NewOpenCLBuffer: %v", err)
	}
	if got, gErr := cl.OpenCLMemory(); gErr != nil || got != 0x5555 {
		t.Fatalf("OpenCLMemory = (%#x, %v)", got, gErr)
	}
	_ = cl.Close()

	glb, err := NewGLBuffer(env, tt, 0x8892, 7, 256, 16)
	if err != nil {
		t.Fatalf("NewGLBuffer: %v", err)
	}
	if info, gErr := glb.GLBuffer(); gErr != nil || info.ID != 7 || info.Size != 256 || info.Offset != 16 {
		t.Fatalf("GLBuffer = (%+v, %v)", info, gErr)
	}
	_ = glb.Close()

	glt, err := NewGLTexture(env, tt, 0x0DE1, 8, 0x8814, 512, 2)
	if err != nil {
		t.Fatalf("NewGLTexture: %v", err)
	}
	if info, gErr := glt.GLTexture(); gErr != nil || info.ID != 8 || info.Format != 0x8814 || info.Layer != 2 {
		t.Fatalf("GLTexture = (%+v, %v)", info, gErr)
	}
	_ = glt.Close()

	cust, err := NewCustomHandleBuffer(env, BufferOpenVINO, tt, 0x7777, 16)
	if err != nil {
		t.Fatalf("NewCustomHandleBuffer: %v", err)
	}
	if got, gErr := cust.CustomHandle(); gErr != nil || got != 0x7777 {
		t.Fatalf("CustomHandle = (%#x, %v)", got, gErr)
	}
	if got, gErr := cust.VulkanMemory(); gErr != nil || got != 0x6666 {
		t.Fatalf("VulkanMemory = (%#x, %v)", got, gErr)
	}
	if got, gErr := cust.HostMemoryAddr(); gErr != nil || got != 0x2222 {
		t.Fatalf("HostMemoryAddr = (%#x, %v)", got, gErr)
	}
	if got, gErr := cust.Offset(); gErr != nil || got != 64 {
		t.Fatalf("Offset = (%d, %v)", got, gErr)
	}
	_ = cust.Close()
}
