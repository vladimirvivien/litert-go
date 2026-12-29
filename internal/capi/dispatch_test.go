package capi

import (
	"encoding/binary"
	"errors"
	"runtime"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"
)

func TestParseABIVersionAndSlotCount(t *testing.T) {
	valid := []struct {
		in        string
		major     int
		minor     int
		patch     int
		wantSlots int
		wantOK    bool
	}{
		{"1.0.0", 1, 0, 0, RuntimeTableSlotsV1_0, true},
		{"1.1.3", 1, 1, 3, RuntimeTableSlotsV1_0, true},
		{"1.2.0", 1, 2, 0, RuntimeTableSlotsV1_2, true},
		{"1.3.0", 1, 3, 0, RuntimeTableSlotsV1_3, true},
		{"1.4.0", 1, 4, 0, RuntimeTableSlotsV1_4, true},
		{"1.5.0", 1, 5, 0, RuntimeTableSlotsV1_5, true},
		{"1.6.0", 1, 6, 0, RuntimeTableSlotsV1_6, true},
		{"1.7.0", 1, 7, 0, RuntimeTableSlotsV1_7, true},
		{"1.9.0", 1, 9, 0, RuntimeTableSlotsV1_7, true},
		{"1.7.0-rc1+build42", 1, 7, 0, RuntimeTableSlotsV1_7, true},
		{"0.9.0", 0, 9, 0, 0, false},
		{"2.0.0", 2, 0, 0, 0, false},
	}
	for _, tc := range valid {
		maj, minV, pat, err := ParseABIVersion(tc.in)
		if err != nil {
			t.Errorf("ParseABIVersion(%q) unexpected error: %v", tc.in, err)
			continue
		}
		if maj != tc.major || minV != tc.minor || pat != tc.patch {
			t.Errorf("ParseABIVersion(%q) = %d.%d.%d, want %d.%d.%d", tc.in, maj, minV, pat, tc.major, tc.minor, tc.patch)
		}
		slots, ok := runtimeTableSlotCount(maj, minV)
		if ok != tc.wantOK || slots != tc.wantSlots {
			t.Errorf("runtimeTableSlotCount(%d, %d) = (%d, %v), want (%d, %v)", maj, minV, slots, ok, tc.wantSlots, tc.wantOK)
		}
	}

	for _, bad := range []string{"", "abc", "1.2", "1.2.x", "-1.0.0", "1.-2.0", "1.0.0.0"} {
		if _, _, _, err := ParseABIVersion(bad); err == nil {
			t.Errorf("ParseABIVersion(%q) succeeded, want error", bad)
		}
	}
}

func TestRuntimeTableSlotsInvariants(t *testing.T) {
	seen := make(map[int]string, len(runtimeTableSlots))
	for name, slot := range runtimeTableSlots {
		if slot < 0 || slot >= RuntimeTableSlotsV1_7 {
			t.Errorf("slot %d for %q out of range [0, %d)", slot, name, RuntimeTableSlotsV1_7)
		}
		if prev, dup := seen[slot]; dup {
			t.Errorf("duplicate slot %d for %q and %q", slot, prev, name)
		}
		seen[slot] = name
	}

	must := map[string]int{
		"LiteRtCompiledModelStartMetricsCollection":     60,
		"LiteRtCompiledModelStopMetricsCollection":      61,
		"LiteRtCompiledModelSetDispatchAnnotation":      66,
		"LiteRtCompiledModelGetDispatchAnnotation":      67,
		"LiteRtCompiledModelRemoveDispatchAnnotation":   68,
		"LiteRtSetTensorBufferEvent":                    114,
		"LiteRtCreateEventFromSyncFenceFd":              120,
		"LiteRtCreateEventFromOpenClEvent":              121,
		"LiteRtCreateEventFromEglSyncFence":             122,
		"LiteRtCreateManagedEvent":                      123,
		"LiteRtGetEventEventType":                       125,
		"LiteRtGetEventSyncFenceFd":                     126,
		"LiteRtGetEventOpenClEvent":                     127,
		"LiteRtGetEventEglSync":                         128,
		"LiteRtGetEventCustomNativeEvent":               129,
		"LiteRtWaitEvent":                               130,
		"LiteRtSignalEvent":                             131,
		"LiteRtIsEventSignaled":                         132,
		"LiteRtDupFdEvent":                              133,
		"LiteRtDestroyEvent":                            134,
		"LiteRtCreateMetrics":                           137,
		"LiteRtAddCustomOpKernelOption":                 157,
		"LiteRtGetTensorBufferHostMemory":               82,
		"LiteRtCreateTensorBufferFromDmaBufBuffer":      87,
		"LiteRtGetTensorBufferDmaBufBuffer":             88,
		"LiteRtCreateTensorBufferFromOpenClMemory":      91,
		"LiteRtGetTensorBufferOpenClMemory":             92,
		"LiteRtGetTensorBufferCustomTensorBufferHandle": 93,
		"LiteRtCreateTensorBufferFromGlBuffer":          94,
		"LiteRtGetTensorBufferGlBuffer":                 95,
		"LiteRtCreateTensorBufferFromGlTexture":         96,
		"LiteRtGetTensorBufferGlTexture":                97,
		"LiteRtCreateTensorBufferFromWebGpuBuffer":      98,
		"LiteRtGetTensorBufferWebGpuBuffer":             99,
		"LiteRtCreateTensorBufferFromWebGpuTexture":     100,
		"LiteRtCreateTensorBufferFromMetalMemory":       101,
		"LiteRtGetTensorBufferMetalMemory":              102,
		"LiteRtGetTensorBufferVulkanMemory":             103,
		"LiteRtGetTensorBufferOffset":                   111,
		"LiteRtCreateTensorBufferFromCustomHandle":      177,
		"LiteRtGetNumMetrics":                           138,
		"LiteRtGetMetric":                               139,
		"LiteRtDestroyMetrics":                          140,
		"LiteRtGetNumAccelerators":                      165,
		"LiteRtGetAccelerator":                          166,
		"LiteRtGetAcceleratorHardwareSupport":           167,
		"LiteRtGetRuntimeAbiVersion":                    178,
		"LiteRtGetCompiledModelLastInferenceDuration":   181,
	}
	for name, want := range must {
		if got, ok := runtimeTableSlots[name]; !ok || got != want {
			t.Errorf("runtimeTableSlots[%q] = (%d, %v), want (%d, true)", name, got, ok, want)
		}
	}
}

func TestNewRuntimeTableSymbolsDispatchAndFallback(t *testing.T) {
	table := make([]uintptr, RuntimeTableSlotsV1_7)

	numCB := purego.NewCallback(func(_ uintptr, outPtr unsafe.Pointer) uintptr {
		*(*uint64)(outPtr) = 7
		return 0
	})
	table[runtimeTableSlots["LiteRtGetNumAccelerators"]] = numCB

	fallbackCalls := make(map[string]int)
	fallback := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		fallbackCalls[name]++
		if name == "LiteRtGetAcceleratorName" {
			return PrepAddr(name, purego.NewCallback(func(_ uintptr, _ unsafe.Pointer) uintptr {
				return 0
			}), ret, args...)
		}
		if name == "LiteRtGetAcceleratorHardwareSupport" {
			return PrepAddr(name, purego.NewCallback(func(_ uintptr, outPtr unsafe.Pointer) uintptr {
				*(*int32)(outPtr) = 2
				return 0
			}), ret, args...)
		}
		return ffi.Fun{}, errors.New("not found")
	}

	syms := NewRuntimeTableSymbols(table, fallback)
	if syms.BindingMode() != BindingModeDispatchTable {
		t.Fatalf("BindingMode = %v, want %v", syms.BindingMode(), BindingModeDispatchTable)
	}

	var pin runtime.Pinner
	defer pin.Unpin()

	// Slotted & non-zero: must use dispatch table without calling fallback.
	var envHandle uintptr
	var num uint64
	st, err := syms.GetNumAccelerators.CallStatus(&pin, Ptr(&pin, &envHandle), Out(&pin, &num))
	if err != nil || st != 0 || num != 7 {
		t.Fatalf("GetNumAccelerators = (st=%d, num=%d, err=%v), want (0, 7, nil)", st, num, err)
	}
	if fallbackCalls["LiteRtGetNumAccelerators"] != 0 {
		t.Fatalf("unexpected fallback for slotted symbol")
	}

	// Unslotted symbol: must fall back.
	var namePtr unsafe.Pointer
	st, err = syms.GetAcceleratorName.CallStatus(&pin, Ptr(&pin, &envHandle), Out(&pin, &namePtr))
	if err != nil || st != 0 || fallbackCalls["LiteRtGetAcceleratorName"] != 1 {
		t.Fatalf("GetAcceleratorName fallback failed: st=%d err=%v calls=%d", st, err, fallbackCalls["LiteRtGetAcceleratorName"])
	}

	// Slotted but zero entry: must fall back.
	var hw int32
	st, err = syms.GetAcceleratorHardwareSupport.CallStatus(&pin, Ptr(&pin, &envHandle), Out(&pin, &hw))
	if err != nil || st != 0 || hw != 2 || fallbackCalls["LiteRtGetAcceleratorHardwareSupport"] != 1 {
		t.Fatalf("GetAcceleratorHardwareSupport fallback failed: st=%d hw=%d err=%v calls=%d", st, hw, err, fallbackCalls["LiteRtGetAcceleratorHardwareSupport"])
	}

	// Truncated older-ABI table with nil fallback: out-of-range slot returns error.
	short := NewRuntimeTableSymbols(make([]uintptr, RuntimeTableSlotsV1_0), nil)
	var verPtr unsafe.Pointer
	if _, verErr := short.GetRuntimeAbiVersion.CallStatus(&pin, Out(&pin, &verPtr)); verErr == nil {
		t.Fatal("expected error for out-of-range slot with nil fallback")
	}
	// Null address error in PrepAddr.
	if _, pErr := PrepAddr("test", 0, &ffi.TypeVoid); pErr == nil {
		t.Fatal("expected error for zero address in PrepAddr")
	}
	if BindingModeDirect.String() != "direct" || BindingModeDispatchTable.String() != "dispatch_table" {
		t.Fatal("unexpected BindingMode.String() output")
	}
}

func TestDecodeAPIVersion(t *testing.T) {
	var raw [APIVersionSize]byte
	binary.LittleEndian.PutUint32(raw[0:4], 2)
	binary.LittleEndian.PutUint32(raw[4:8], 5)
	binary.LittleEndian.PutUint32(raw[8:12], 1)

	maj, minV, pat, err := DecodeAPIVersion(raw[:])
	if err != nil || maj != 2 || minV != 5 || pat != 1 {
		t.Fatalf("DecodeAPIVersion = (%d, %d, %d, %v), want (2, 5, 1, nil)", maj, minV, pat, err)
	}
	if _, _, _, shortErr := DecodeAPIVersion(raw[:APIVersionSize-1]); shortErr == nil {
		t.Fatal("expected error for truncated API version buffer")
	}
}
