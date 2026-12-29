package capi

import (
	"errors"
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"unsafe"

	"github.com/jupiterrider/ffi"
)

// BindingMode reports how Symbols resolves LiteRT C API function addresses.
type BindingMode int

const (
	// BindingModeDirect resolves each function directly via shared-library exports.
	BindingModeDirect BindingMode = iota
	// BindingModeDispatchTable resolves functions through kLiteRtRuntimeBuiltin
	// (LiteRtRuntimeCApiStruct), falling back to direct exports for unslotted or
	// absent entries.
	BindingModeDispatchTable
)

// String returns the canonical name for the symbol binding mode.
func (m BindingMode) String() string {
	switch m {
	case BindingModeDirect:
		return "direct"
	case BindingModeDispatchTable:
		return "dispatch_table"
	default:
		return fmt.Sprintf("BindingMode(%d)", int(m))
	}
}

// LiteRtRuntimeCApiStruct export name and append-only slot counts per 1.x ABI minor.
const (
	RuntimeBuiltinSymbol = "kLiteRtRuntimeBuiltin"

	RuntimeTableSlotsV1_0 = 168
	RuntimeTableSlotsV1_2 = 177
	RuntimeTableSlotsV1_3 = 178
	RuntimeTableSlotsV1_4 = 179
	RuntimeTableSlotsV1_5 = 181
	RuntimeTableSlotsV1_6 = 182
	RuntimeTableSlotsV1_7 = 183
)

// runtimeTableSlots maps LiteRT C API symbol names to their pointer indices in
// LiteRtRuntimeCApiStruct (verified against LiteRT 2.5.0).
var runtimeTableSlots = map[string]int{
	"LiteRtCreateEnvironment":                                    0,
	"LiteRtDestroyEnvironment":                                   1,
	"LiteRtAddEnvironmentOptions":                                3,
	"LiteRtEnvironmentHasGpuEnvironment":                         8,
	"LiteRtGetTensorName":                                        10,
	"LiteRtGetTensorTypeId":                                      12,
	"LiteRtGetUnrankedTensorType":                                13,
	"LiteRtGetRankedTensorType":                                  14,
	"LiteRtGetQuantizationTypeId":                                15,
	"LiteRtGetPerTensorQuantization":                             16,
	"LiteRtGetPerChannelQuantization":                            17,
	"LiteRtGetTensorWeights":                                     21,
	"LiteRtGetNumSubgraphInputs":                                 22,
	"LiteRtGetSubgraphInput":                                     23,
	"LiteRtGetNumSubgraphOutputs":                                24,
	"LiteRtGetSubgraphOutput":                                    25,
	"LiteRtGetSignatureKey":                                      28,
	"LiteRtGetNumSignatureInputs":                                30,
	"LiteRtGetSignatureInputName":                                31,
	"LiteRtGetSignatureInputTensorByIndex":                       32,
	"LiteRtGetNumSignatureOutputs":                               33,
	"LiteRtGetSignatureOutputName":                               34,
	"LiteRtGetSignatureOutputTensorByIndex":                      35,
	"LiteRtCreateModelFromFile":                                  36,
	"LiteRtCreateModelFromBuffer":                                37,
	"LiteRtGetModelMetadata":                                     38,
	"LiteRtGetMainModelSubgraphIndex":                            40,
	"LiteRtGetNumModelSubgraphs":                                 41,
	"LiteRtGetModelSubgraph":                                     42,
	"LiteRtGetNumModelSignatures":                                43,
	"LiteRtGetModelSignature":                                    44,
	"LiteRtDestroyModel":                                         45,
	"LiteRtCreateCompiledModel":                                  49,
	"LiteRtGetCompiledModelInputBufferRequirements":              50,
	"LiteRtGetCompiledModelOutputBufferRequirements":             51,
	"LiteRtGetCompiledModelInputTensorLayout":                    52,
	"LiteRtGetCompiledModelOutputTensorLayouts":                  53,
	"LiteRtRunCompiledModel":                                     54,
	"LiteRtRunCompiledModelWithOptions":                          55,
	"LiteRtRunCompiledModelAsync":                                56,
	"LiteRtRunCompiledModelAsyncWithOptions":                     57,
	"LiteRtSetCompiledModelCancellationFunction":                 58,
	"LiteRtDestroyCompiledModel":                                 59,
	"LiteRtCompiledModelStartMetricsCollection":                  60,
	"LiteRtCompiledModelStopMetricsCollection":                   61,
	"LiteRtCompiledModelIsFullyAccelerated":                      62,
	"LiteRtCompiledModelGetProfiler":                             63,
	"LiteRtCompiledModelResizeInputTensor":                       64,
	"LiteRtCompiledModelResizeInputTensorNonStrict":              65,
	"LiteRtCompiledModelSetDispatchAnnotation":                   66,
	"LiteRtCompiledModelGetDispatchAnnotation":                   67,
	"LiteRtCompiledModelRemoveDispatchAnnotation":                68,
	"LiteRtCompiledModelClearErrors":                             70,
	"LiteRtCompiledModelGetErrorMessages":                        71,
	"LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes":   74,
	"LiteRtGetTensorBufferRequirementsSupportedTensorBufferType": 75,
	"LiteRtGetTensorBufferRequirementsBufferSize":                76,
	"LiteRtGetTensorBufferRequirementsAlignment":                 78,
	"LiteRtCreateTensorBufferFromHostMemory":                     81,
	"LiteRtGetTensorBufferHostMemory":                            82,
	"LiteRtCreateTensorBufferFromDmaBufBuffer":                   87,
	"LiteRtGetTensorBufferDmaBufBuffer":                          88,
	"LiteRtCreateTensorBufferFromOpenClMemory":                   91,
	"LiteRtGetTensorBufferOpenClMemory":                          92,
	"LiteRtGetTensorBufferCustomTensorBufferHandle":              93,
	"LiteRtCreateTensorBufferFromGlBuffer":                       94,
	"LiteRtGetTensorBufferGlBuffer":                              95,
	"LiteRtCreateTensorBufferFromGlTexture":                      96,
	"LiteRtGetTensorBufferGlTexture":                             97,
	"LiteRtCreateTensorBufferFromWebGpuBuffer":                   98,
	"LiteRtGetTensorBufferWebGpuBuffer":                          99,
	"LiteRtCreateTensorBufferFromWebGpuTexture":                  100,
	"LiteRtCreateTensorBufferFromMetalMemory":                    101,
	"LiteRtGetTensorBufferMetalMemory":                           102,
	"LiteRtGetTensorBufferVulkanMemory":                          103,
	"LiteRtCreateManagedTensorBuffer":                            104,
	"LiteRtCreateManagedTensorBufferFromRequirements":            105,
	"LiteRtDuplicateTensorBuffer":                                106,
	"LiteRtGetTensorBufferType":                                  107,
	"LiteRtGetTensorBufferTensorType":                            108,
	"LiteRtGetTensorBufferSize":                                  109,
	"LiteRtGetTensorBufferPackedSize":                            110,
	"LiteRtGetTensorBufferOffset":                                111,
	"LiteRtHasTensorBufferEvent":                                 112,
	"LiteRtGetTensorBufferEvent":                                 113,
	"LiteRtSetTensorBufferEvent":                                 114,
	"LiteRtClearTensorBufferEvent":                               115,
	"LiteRtLockTensorBuffer":                                     116,
	"LiteRtUnlockTensorBuffer":                                   117,
	"LiteRtClearTensorBuffer":                                    118,
	"LiteRtDestroyTensorBuffer":                                  119,
	"LiteRtCreateEventFromSyncFenceFd":                           120,
	"LiteRtCreateEventFromOpenClEvent":                           121,
	"LiteRtCreateEventFromEglSyncFence":                          122,
	"LiteRtCreateManagedEvent":                                   123,
	"LiteRtGetEventEventType":                                    125,
	"LiteRtGetEventSyncFenceFd":                                  126,
	"LiteRtGetEventOpenClEvent":                                  127,
	"LiteRtGetEventEglSync":                                      128,
	"LiteRtGetEventCustomNativeEvent":                            129,
	"LiteRtWaitEvent":                                            130,
	"LiteRtSignalEvent":                                          131,
	"LiteRtIsEventSignaled":                                      132,
	"LiteRtDupFdEvent":                                           133,
	"LiteRtDestroyEvent":                                         134,
	"LiteRtCreateMetrics":                                        137,
	"LiteRtGetNumMetrics":                                        138,
	"LiteRtGetMetric":                                            139,
	"LiteRtDestroyMetrics":                                       140,
	"LiteRtCreateOpaqueOptions":                                  141,
	"LiteRtDestroyOpaqueOptions":                                 142,
	"LiteRtCreateOptions":                                        151,
	"LiteRtDestroyOptions":                                       152,
	"LiteRtSetOptionsHardwareAccelerators":                       153,
	"LiteRtGetOptionsHardwareAccelerators":                       154,
	"LiteRtAddOpaqueOptions":                                     155,
	"LiteRtAddCustomOpKernelOption":                              157,
	"LiteRtAddExternalTensorBinding":                             158,
	"LiteRtEnvironmentSupportsFP16":                              162,
	"LiteRtCreateModelFromFd":                                    163,
	"LiteRtGetBlockWiseQuantization":                             164,
	"LiteRtGetNumAccelerators":                                   165,
	"LiteRtGetAccelerator":                                       166,
	"LiteRtGetAcceleratorHardwareSupport":                        167,
	"LiteRtCompiledModelIsNonCpuFullyAccelerated":                168,
	"LiteRtCompiledModelGetDelegationMetrics":                    169,
	"LiteRtGetDelegationMetricsTotalNodeCount":                   170,
	"LiteRtGetNumDelegationMetricsAccelerators":                  171,
	"LiteRtGetDelegationMetricsAccelerator":                      172,
	"LiteRtGetAcceleratorDelegationMetricsName":                  173,
	"LiteRtGetAcceleratorDelegationMetricsHardwareType":          174,
	"LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount":    175,
	"LiteRtGetAcceleratorDelegationMetricsPartitionCount":        176,
	"LiteRtCreateTensorBufferFromCustomHandle":                   177,
	"LiteRtGetRuntimeAbiVersion":                                 178,
	"LiteRtGetCompiledModelLastInferenceDuration":                181,
}

// ParseABIVersion parses a LiteRT runtime ABI semver string ("X.Y.Z", with an
// optional "-prerelease" or "+build" suffix after Z).
func ParseABIVersion(s string) (major, minor, patch int, err error) {
	parts := strings.Split(s, ".")
	if len(parts) != 3 {
		return 0, 0, 0, fmt.Errorf("capi: invalid ABI version %q", s)
	}
	major, err = parseNonNegInt(parts[0])
	if err != nil {
		return 0, 0, 0, fmt.Errorf("capi: invalid ABI version %q: %w", s, err)
	}
	minor, err = parseNonNegInt(parts[1])
	if err != nil {
		return 0, 0, 0, fmt.Errorf("capi: invalid ABI version %q: %w", s, err)
	}
	patchPart := parts[2]
	if idx := strings.IndexAny(patchPart, "-+"); idx >= 0 {
		patchPart = patchPart[:idx]
	}
	patch, err = parseNonNegInt(patchPart)
	if err != nil {
		return 0, 0, 0, fmt.Errorf("capi: invalid ABI version %q: %w", s, err)
	}
	return major, minor, patch, nil
}

func parseNonNegInt(s string) (int, error) {
	if s == "" {
		return 0, errors.New("empty numeric component")
	}
	v, err := strconv.Atoi(s)
	if err != nil || v < 0 {
		return 0, fmt.Errorf("invalid numeric component %q", s)
	}
	return v, nil
}

func runtimeTableSlotCount(major, minor int) (int, bool) {
	if major != 1 || minor < 0 {
		return 0, false
	}
	switch {
	case minor >= 7:
		return RuntimeTableSlotsV1_7, true
	case minor == 6:
		return RuntimeTableSlotsV1_6, true
	case minor == 5:
		return RuntimeTableSlotsV1_5, true
	case minor == 4:
		return RuntimeTableSlotsV1_4, true
	case minor == 3:
		return RuntimeTableSlotsV1_3, true
	case minor == 2:
		return RuntimeTableSlotsV1_2, true
	default:
		return RuntimeTableSlotsV1_0, true
	}
}

// PrepAddr constructs an ffi.Fun for a pre-resolved native function address.
func PrepAddr(name string, addr uintptr, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
	if addr == 0 {
		return ffi.Fun{}, fmt.Errorf("capi: null function address for %q", name)
	}
	f := ffi.Fun{Addr: addr, Cif: new(ffi.Cif)}
	if status := ffi.PrepCif(f.Cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); status != ffi.OK {
		return ffi.Fun{}, fmt.Errorf("%s: error preparing function: %s", name, status)
	}
	return f, nil
}

// AddrToPointer converts a non-Go C address (outside the Go heap) into an
// unsafe.Pointer for reading or writing C-owned callback buffers.
func AddrToPointer(addr uintptr) unsafe.Pointer {
	return cAddrToPointer(addr)
}

// cAddrToPointer converts the address of an exported static C object (outside
// the Go heap) into an unsafe.Pointer.
func cAddrToPointer(addr uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&addr))
}

func readRuntimeTableSlot(tablePtr unsafe.Pointer, slot, slotCount int) uintptr {
	return unsafe.Slice((*uintptr)(tablePtr), slotCount)[slot]
}

// NewRuntimeTablePrep returns a PrepFunc that resolves symbols from table using
// LiteRtRuntimeCApiStruct slot indices, falling back to fallback when a symbol
// is unslotted, out of bounds, or null.
func NewRuntimeTablePrep(table []uintptr, fallback PrepFunc) PrepFunc {
	return func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		if slot, ok := runtimeTableSlots[name]; ok && slot < len(table) && table[slot] != 0 {
			return PrepAddr(name, table[slot], ret, args...)
		}
		if fallback == nil {
			return ffi.Fun{}, fmt.Errorf("capi: symbol %q unavailable in runtime dispatch table", name)
		}
		return fallback(name, ret, args...)
	}
}

// NewRuntimeTableSymbols builds a Symbols table backed by a caller-supplied
// LiteRtRuntimeCApiStruct pointer slice with optional fallback resolution.
func NewRuntimeTableSymbols(table []uintptr, fallback PrepFunc) *Symbols {
	syms := NewSymbols(NewRuntimeTablePrep(table, fallback))
	syms.bindingMode = BindingModeDispatchTable
	return syms
}

func probeRuntimeTable(lib ffi.Lib) (unsafe.Pointer, int, bool) {
	addr, err := lib.Get(RuntimeBuiltinSymbol)
	if err != nil || addr == 0 {
		return nil, 0, false
	}
	ptr := cAddrToPointer(addr)
	if readRuntimeTableSlot(ptr, 0, 2) == 0 || readRuntimeTableSlot(ptr, 1, 2) == 0 {
		return nil, 0, false
	}

	verPrep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		fun, pErr := lib.Prep(name, ret, args...)
		if pErr == nil {
			return fun, nil
		}
		slot := runtimeTableSlots[name]
		fnAddr := readRuntimeTableSlot(ptr, slot, slot+1)
		if fnAddr == 0 {
			return ffi.Fun{}, pErr
		}
		return PrepAddr(name, fnAddr, ret, args...)
	}
	abiFn := NewLazyFun(verPrep, "LiteRtGetRuntimeAbiVersion", &ffi.TypeSint32, &ffi.TypePointer)

	var pin runtime.Pinner
	defer pin.Unpin()
	var verPtr unsafe.Pointer
	st, callErr := abiFn.CallStatus(&pin, Out(&pin, &verPtr))
	if callErr != nil || st != 0 || verPtr == nil {
		return nil, 0, false
	}
	major, minor, _, parseErr := ParseABIVersion(GoString(verPtr))
	if parseErr != nil {
		return nil, 0, false
	}
	slotCount, ok := runtimeTableSlotCount(major, minor)
	if !ok {
		return nil, 0, false
	}
	return ptr, slotCount, true
}

func newLibraryDispatchPrep(lib ffi.Lib) (PrepFunc, BindingMode) {
	ptr, slotCount, ok := probeRuntimeTable(lib)
	if !ok {
		return lib.Prep, BindingModeDirect
	}
	table := unsafe.Slice((*uintptr)(ptr), slotCount)
	return NewRuntimeTablePrep(table, lib.Prep), BindingModeDispatchTable
}
