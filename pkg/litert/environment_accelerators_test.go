package litert

import (
	"encoding/binary"
	"errors"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

func TestAcceleratorInfoString(t *testing.T) {
	cases := []struct {
		info AcceleratorInfo
		want string
	}{
		{AcceleratorInfo{Index: 0, Name: "CpuAccelerator", HardwareSupport: AccelCPU, Version: "2.5.0"}, "CpuAccelerator (CPU, v2.5.0)"},
		{AcceleratorInfo{Index: 1, Name: "WebGpuAccelerator", HardwareSupport: AccelGPU}, "WebGpuAccelerator (GPU)"},
		{AcceleratorInfo{Index: 2, HardwareSupport: AccelCPU | AccelGPU, Version: "1.0.0"}, "accelerator[2] (CPU|GPU, v1.0.0)"},
		{AcceleratorInfo{Index: 3, HardwareSupport: AccelNPU}, "accelerator[3] (NPU)"},
	}
	for _, tc := range cases {
		if got := tc.info.String(); got != tc.want {
			t.Errorf("String() = %q, want %q", got, tc.want)
		}
	}
}

func TestEnvironmentAcceleratorsClosedAndNil(t *testing.T) {
	var nilEnv *Environment
	if _, err := nilEnv.Accelerators(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Environment.Accelerators() = %v, want ErrClosed", err)
	}
	closedEnv := &Environment{}
	closedEnv.closed.Store(true)
	if _, err := closedEnv.Accelerators(); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Environment.Accelerators() = %v, want ErrClosed", err)
	}
	var nilEng *Engine
	if _, err := nilEng.Accelerators(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Engine.Accelerators() = %v, want ErrClosed", err)
	}
	closedEng := &Engine{}
	closedEng.closed.Store(true)
	if _, err := closedEng.Accelerators(); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Engine.Accelerators() = %v, want ErrClosed", err)
	}
}

func TestEnvironmentAcceleratorsFullAndOptionalMetadata(t *testing.T) {
	cpuName := capi.CBytes("CpuAccelerator")
	gpuName := capi.CBytes("WebGpuAccelerator")

	buildSyms := func(includeMeta bool) *capi.Symbols {
		prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
			var addr uintptr
			switch name {
			case "LiteRtGetNumAccelerators":
				addr = purego.NewCallback(func(_ uintptr, outPtr unsafe.Pointer) uintptr {
					*(*uint64)(outPtr) = 2
					return 0
				})
			case "LiteRtGetAccelerator":
				addr = purego.NewCallback(func(_ uintptr, idx uint64, outPtr unsafe.Pointer) uintptr {
					*(*uintptr)(outPtr) = uintptr(0x100 + idx)
					return 0
				})
			case "LiteRtGetAcceleratorHardwareSupport":
				addr = purego.NewCallback(func(acc uintptr, outPtr unsafe.Pointer) uintptr {
					if acc == 0x100 {
						*(*int32)(outPtr) = int32(AccelCPU)
					} else {
						*(*int32)(outPtr) = int32(AccelGPU)
					}
					return 0
				})
			case "LiteRtGetAcceleratorName":
				if !includeMeta {
					return ffi.Fun{}, errors.New("missing optional symbol")
				}
				addr = purego.NewCallback(func(acc uintptr, outPtr unsafe.Pointer) uintptr {
					if acc == 0x100 {
						*(*unsafe.Pointer)(outPtr) = unsafe.Pointer(&cpuName[0])
					} else {
						*(*unsafe.Pointer)(outPtr) = unsafe.Pointer(&gpuName[0])
					}
					return 0
				})
			case "LiteRtGetAcceleratorVersion":
				if !includeMeta {
					return ffi.Fun{}, errors.New("missing optional symbol")
				}
				addr = purego.NewCallback(func(acc uintptr, outPtr unsafe.Pointer) uintptr {
					dst := unsafe.Slice((*byte)(outPtr), capi.APIVersionSize)
					binary.LittleEndian.PutUint32(dst[0:4], 2)
					if acc == 0x100 {
						binary.LittleEndian.PutUint32(dst[4:8], 5)
						binary.LittleEndian.PutUint32(dst[8:12], 0)
					} else {
						binary.LittleEndian.PutUint32(dst[4:8], 1)
						binary.LittleEndian.PutUint32(dst[8:12], 3)
					}
					return 0
				})
			default:
				return ffi.Fun{}, errors.New("unexpected symbol: " + name)
			}
			return capi.PrepAddr(name, addr, ret, args...)
		}
		return capi.NewSymbols(prep)
	}

	envFull := &Environment{syms: buildSyms(true), handle: 1}
	got, err := envFull.Accelerators()
	if err != nil {
		t.Fatalf("Accelerators(full): %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("len(got) = %d, want 2", len(got))
	}
	if got[0].Index != 0 || got[0].Name != "CpuAccelerator" || got[0].HardwareSupport != AccelCPU || got[0].Version != "2.5.0" {
		t.Fatalf("got[0] = %+v, unexpected", got[0])
	}
	if got[1].Index != 1 || got[1].Name != "WebGpuAccelerator" || got[1].HardwareSupport != AccelGPU || got[1].Version != "2.1.3" {
		t.Fatalf("got[1] = %+v, unexpected", got[1])
	}

	envMinimal := &Environment{syms: buildSyms(false), handle: 1}
	gotMin, err := envMinimal.Accelerators()
	if err != nil {
		t.Fatalf("Accelerators(minimal): %v", err)
	}
	if len(gotMin) != 2 {
		t.Fatalf("len(gotMin) = %d, want 2", len(gotMin))
	}
	if gotMin[0].Name != "" || gotMin[0].Version != "" || gotMin[0].HardwareSupport != AccelCPU {
		t.Fatalf("gotMin[0] = %+v, unexpected", gotMin[0])
	}
	if gotMin[1].Name != "" || gotMin[1].Version != "" || gotMin[1].HardwareSupport != AccelGPU {
		t.Fatalf("gotMin[1] = %+v, unexpected", gotMin[1])
	}
}
