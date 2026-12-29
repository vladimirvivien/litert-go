package capi

import "github.com/jupiterrider/ffi"

// Symbols holds lazily resolved LiteRT 2.5.0+ C API entry points.
type Symbols struct {
	bindingMode BindingMode

	// Runtime
	GetRuntimeAbiVersion *LazyFun

	// Environment & Accelerators
	CreateEnvironment             *LazyFun
	AddEnvironmentOptions         *LazyFun
	EnvironmentSupportsFP16       *LazyFun
	EnvironmentHasGpuEnvironment  *LazyFun
	DestroyEnvironment            *LazyFun
	GetNumAccelerators            *LazyFun
	GetAccelerator                *LazyFun
	GetAcceleratorHardwareSupport *LazyFun
	GetAcceleratorName            *LazyFun
	GetAcceleratorVersion         *LazyFun

	// Options & Opaque options
	CreateOptions                  *LazyFun
	DestroyOptions                 *LazyFun
	SetOptionsHardwareAccelerators *LazyFun
	GetOptionsHardwareAccelerators *LazyFun
	AddOpaqueOptions               *LazyFun
	CreateOpaqueOptions            *LazyFun
	DestroyOpaqueOptions           *LazyFun
	AddCustomOpKernelOption        *LazyFun
	AddExternalTensorBinding       *LazyFun

	// Model, Signature, Subgraph, Tensor, Metadata
	CreateModelFromFile             *LazyFun
	CreateModelFromBuffer           *LazyFun
	CreateModelFromFd               *LazyFun
	DestroyModel                    *LazyFun
	GetModelMetadata                *LazyFun
	GetNumModelSignatures           *LazyFun
	GetModelSignature               *LazyFun
	GetMainModelSubgraphIndex       *LazyFun
	GetNumModelSubgraphs            *LazyFun
	GetModelSubgraph                *LazyFun
	GetSubgraphName                 *LazyFun
	GetNumSubgraphInputs            *LazyFun
	GetSubgraphInput                *LazyFun
	GetNumSubgraphOutputs           *LazyFun
	GetSubgraphOutput               *LazyFun
	GetSignatureKey                 *LazyFun
	GetNumSignatureInputs           *LazyFun
	GetSignatureInputName           *LazyFun
	GetSignatureInputTensorByIndex  *LazyFun
	GetNumSignatureOutputs          *LazyFun
	GetSignatureOutputName          *LazyFun
	GetSignatureOutputTensorByIndex *LazyFun
	GetTensorName                   *LazyFun
	GetTensorTypeId                 *LazyFun
	GetRankedTensorType             *LazyFun
	GetUnrankedTensorType           *LazyFun
	GetQuantizationTypeId           *LazyFun
	GetPerTensorQuantization        *LazyFun
	GetPerChannelQuantization       *LazyFun
	GetBlockWiseQuantization        *LazyFun
	GetTensorWeights                *LazyFun
	GetWeightsBytes                 *LazyFun

	// CompiledModel & Diagnostics & DelegationMetrics
	CreateCompiledModel                           *LazyFun
	DestroyCompiledModel                          *LazyFun
	GetCompiledModelInputBufferRequirements       *LazyFun
	GetCompiledModelOutputBufferRequirements      *LazyFun
	GetCompiledModelInputTensorLayout             *LazyFun
	GetCompiledModelOutputTensorLayouts           *LazyFun
	CompiledModelResizeInputTensor                *LazyFun
	CompiledModelResizeInputTensorNonStrict       *LazyFun
	RunCompiledModel                              *LazyFun
	RunCompiledModelAsync                         *LazyFun
	RunCompiledModelWithOptions                   *LazyFun
	RunCompiledModelAsyncWithOptions              *LazyFun
	SetCompiledModelCancellationFunction          *LazyFun
	GetCompiledModelLastInferenceDuration         *LazyFun
	CompiledModelIsFullyAccelerated               *LazyFun
	CompiledModelIsNonCpuFullyAccelerated         *LazyFun
	CompiledModelGetDelegationMetrics             *LazyFun
	GetDelegationMetricsTotalNodeCount            *LazyFun
	GetNumDelegationMetricsAccelerators           *LazyFun
	GetDelegationMetricsAccelerator               *LazyFun
	GetAcceleratorDelegationMetricsName           *LazyFun
	GetAcceleratorDelegationMetricsHardwareType   *LazyFun
	GetAcceleratorDelegationMetricsDelegatedCount *LazyFun
	GetAcceleratorDelegationMetricsPartitionCount *LazyFun
	CompiledModelGetProfiler                      *LazyFun
	CompiledModelStartMetricsCollection           *LazyFun
	CompiledModelStopMetricsCollection            *LazyFun
	CompiledModelSetDispatchAnnotation            *LazyFun
	CompiledModelGetDispatchAnnotation            *LazyFun
	CompiledModelRemoveDispatchAnnotation         *LazyFun
	CompiledModelClearErrors                      *LazyFun
	CompiledModelGetErrorMessages                 *LazyFun

	// Metrics
	CreateMetrics  *LazyFun
	GetNumMetrics  *LazyFun
	GetMetric      *LazyFun
	DestroyMetrics *LazyFun
	AppendMetric   *LazyFun

	// Profiler
	CreateProfiler                *LazyFun
	DestroyProfiler               *LazyFun
	StartProfiler                 *LazyFun
	StopProfiler                  *LazyFun
	ResetProfiler                 *LazyFun
	SetProfilerCurrentEventSource *LazyFun
	GetNumProfilerEvents          *LazyFun
	GetProfilerEvents             *LazyFun
	GetProfileSummary             *LazyFun

	// TensorBufferRequirements, TensorBuffer, Event
	GetNumTensorBufferRequirementsSupportedTypes *LazyFun
	GetTensorBufferRequirementsSupportedType     *LazyFun
	GetTensorBufferRequirementsBufferSize        *LazyFun
	GetTensorBufferRequirementsAlignment         *LazyFun
	CreateManagedTensorBuffer                    *LazyFun
	CreateManagedTensorBufferFromRequirements    *LazyFun
	CreateTensorBufferFromHostMemory             *LazyFun
	GetTensorBufferHostMemory                    *LazyFun
	CreateTensorBufferFromDmaBufBuffer           *LazyFun
	GetTensorBufferDmaBufBuffer                  *LazyFun
	CreateTensorBufferFromOpenClMemory           *LazyFun
	GetTensorBufferOpenClMemory                  *LazyFun
	CreateTensorBufferFromCustomHandle           *LazyFun
	GetTensorBufferCustomTensorBufferHandle      *LazyFun
	CreateTensorBufferFromGlBuffer               *LazyFun
	GetTensorBufferGlBuffer                      *LazyFun
	CreateTensorBufferFromGlTexture              *LazyFun
	GetTensorBufferGlTexture                     *LazyFun
	CreateTensorBufferFromWebGpuBuffer           *LazyFun
	GetTensorBufferWebGpuBuffer                  *LazyFun
	CreateTensorBufferFromWebGpuTexture          *LazyFun
	CreateTensorBufferFromMetalMemory            *LazyFun
	GetTensorBufferMetalMemory                   *LazyFun
	GetTensorBufferVulkanMemory                  *LazyFun
	DuplicateTensorBuffer                        *LazyFun
	GetTensorBufferType                          *LazyFun
	GetTensorBufferTensorType                    *LazyFun
	GetTensorBufferSize                          *LazyFun
	GetTensorBufferPackedSize                    *LazyFun
	GetTensorBufferOffset                        *LazyFun
	LockTensorBuffer                             *LazyFun
	UnlockTensorBuffer                           *LazyFun
	ClearTensorBuffer                            *LazyFun
	HasTensorBufferEvent                         *LazyFun
	GetTensorBufferEvent                         *LazyFun
	SetTensorBufferEvent                         *LazyFun
	ClearTensorBufferEvent                       *LazyFun
	DestroyTensorBuffer                          *LazyFun
	CreateEventFromSyncFenceFd                   *LazyFun
	CreateEventFromOpenClEvent                   *LazyFun
	CreateEventFromEglSyncFence                  *LazyFun
	CreateManagedEvent                           *LazyFun
	GetEventEventType                            *LazyFun
	GetEventSyncFenceFd                          *LazyFun
	GetEventOpenClEvent                          *LazyFun
	GetEventEglSync                              *LazyFun
	GetEventCustomNativeEvent                    *LazyFun
	WaitEvent                                    *LazyFun
	SignalEvent                                  *LazyFun
	IsEventSignaled                              *LazyFun
	DupFdEvent                                   *LazyFun
	DestroyEvent                                 *LazyFun
}

// BindingMode reports whether s resolves symbols through kLiteRtRuntimeBuiltin
// or direct shared-library exports.
func (s *Symbols) BindingMode() BindingMode {
	if s == nil {
		return BindingModeDirect
	}
	return s.bindingMode
}

// NewLibrarySymbols binds a Symbols table against a loaded ffi.Lib, preferring
// kLiteRtRuntimeBuiltin when its ABI version is recognized and falling back to
// direct symbol lookup for unslotted, absent, or unrecognized layouts.
func NewLibrarySymbols(lib ffi.Lib) *Symbols {
	prep, mode := newLibraryDispatchPrep(lib)
	syms := NewSymbols(prep)
	syms.bindingMode = mode
	return syms
}

// NewDirectLibrarySymbols binds a Symbols table strictly against direct
// shared-library exports, bypassing kLiteRtRuntimeBuiltin probing.
func NewDirectLibrarySymbols(lib ffi.Lib) *Symbols {
	syms := NewSymbols(lib.Prep)
	syms.bindingMode = BindingModeDirect
	return syms
}

// NewSymbols binds every LiteRT 2.5.0+ C API function against prep.
func NewSymbols(prep PrepFunc) *Symbols {
	fn := func(name string, ret *ffi.Type, args ...*ffi.Type) *LazyFun {
		return NewLazyFun(prep, name, ret, args...)
	}
	s32 := &ffi.TypeSint32
	u32 := &ffi.TypeUint32
	u64 := &ffi.TypeUint64
	s64 := &ffi.TypeSint64
	u8 := &ffi.TypeUint8
	ptr := &ffi.TypePointer
	void := &ffi.TypeVoid

	return &Symbols{
		GetRuntimeAbiVersion: fn("LiteRtGetRuntimeAbiVersion", s32, ptr),

		CreateEnvironment:             fn("LiteRtCreateEnvironment", s32, s32, ptr, ptr),
		AddEnvironmentOptions:         fn("LiteRtAddEnvironmentOptions", s32, ptr, s32, ptr, u8),
		EnvironmentSupportsFP16:       fn("LiteRtEnvironmentSupportsFP16", s32, ptr, ptr),
		EnvironmentHasGpuEnvironment:  fn("LiteRtEnvironmentHasGpuEnvironment", void, ptr, ptr),
		DestroyEnvironment:            fn("LiteRtDestroyEnvironment", void, ptr),
		GetNumAccelerators:            fn("LiteRtGetNumAccelerators", s32, ptr, ptr),
		GetAccelerator:                fn("LiteRtGetAccelerator", s32, ptr, u64, ptr),
		GetAcceleratorHardwareSupport: fn("LiteRtGetAcceleratorHardwareSupport", s32, ptr, ptr),
		GetAcceleratorName:            fn("LiteRtGetAcceleratorName", s32, ptr, ptr),
		GetAcceleratorVersion:         fn("LiteRtGetAcceleratorVersion", s32, ptr, ptr),

		CreateOptions:                  fn("LiteRtCreateOptions", s32, ptr),
		DestroyOptions:                 fn("LiteRtDestroyOptions", void, ptr),
		SetOptionsHardwareAccelerators: fn("LiteRtSetOptionsHardwareAccelerators", s32, ptr, s32),
		GetOptionsHardwareAccelerators: fn("LiteRtGetOptionsHardwareAccelerators", s32, ptr, ptr),
		AddOpaqueOptions:               fn("LiteRtAddOpaqueOptions", s32, ptr, ptr),
		CreateOpaqueOptions:            fn("LiteRtCreateOpaqueOptions", s32, ptr, ptr, ptr, ptr),
		DestroyOpaqueOptions:           fn("LiteRtDestroyOpaqueOptions", void, ptr),
		AddCustomOpKernelOption:        fn("LiteRtAddCustomOpKernelOption", s32, ptr, ptr, s32, ptr, ptr),
		AddExternalTensorBinding:       fn("LiteRtAddExternalTensorBinding", s32, ptr, ptr, ptr, ptr, s32),

		CreateModelFromFile:             fn("LiteRtCreateModelFromFile", s32, ptr, ptr, ptr),
		CreateModelFromBuffer:           fn("LiteRtCreateModelFromBuffer", s32, ptr, ptr, u64, ptr),
		CreateModelFromFd:               fn("LiteRtCreateModelFromFd", s32, ptr, s32, u64, u64, ptr),
		DestroyModel:                    fn("LiteRtDestroyModel", void, ptr),
		GetModelMetadata:                fn("LiteRtGetModelMetadata", s32, ptr, ptr, ptr, ptr),
		GetNumModelSignatures:           fn("LiteRtGetNumModelSignatures", s32, ptr, ptr),
		GetModelSignature:               fn("LiteRtGetModelSignature", s32, ptr, u64, ptr),
		GetMainModelSubgraphIndex:       fn("LiteRtGetMainModelSubgraphIndex", s32, ptr, ptr),
		GetNumModelSubgraphs:            fn("LiteRtGetNumModelSubgraphs", s32, ptr, ptr),
		GetModelSubgraph:                fn("LiteRtGetModelSubgraph", s32, ptr, u64, ptr),
		GetSubgraphName:                 fn("LiteRtGetSubgraphName", s32, ptr, ptr),
		GetNumSubgraphInputs:            fn("LiteRtGetNumSubgraphInputs", s32, ptr, ptr),
		GetSubgraphInput:                fn("LiteRtGetSubgraphInput", s32, ptr, u64, ptr),
		GetNumSubgraphOutputs:           fn("LiteRtGetNumSubgraphOutputs", s32, ptr, ptr),
		GetSubgraphOutput:               fn("LiteRtGetSubgraphOutput", s32, ptr, u64, ptr),
		GetSignatureKey:                 fn("LiteRtGetSignatureKey", s32, ptr, ptr),
		GetNumSignatureInputs:           fn("LiteRtGetNumSignatureInputs", s32, ptr, ptr),
		GetSignatureInputName:           fn("LiteRtGetSignatureInputName", s32, ptr, u64, ptr),
		GetSignatureInputTensorByIndex:  fn("LiteRtGetSignatureInputTensorByIndex", s32, ptr, u64, ptr),
		GetNumSignatureOutputs:          fn("LiteRtGetNumSignatureOutputs", s32, ptr, ptr),
		GetSignatureOutputName:          fn("LiteRtGetSignatureOutputName", s32, ptr, u64, ptr),
		GetSignatureOutputTensorByIndex: fn("LiteRtGetSignatureOutputTensorByIndex", s32, ptr, u64, ptr),
		GetTensorName:                   fn("LiteRtGetTensorName", s32, ptr, ptr),
		GetTensorTypeId:                 fn("LiteRtGetTensorTypeId", s32, ptr, ptr),
		GetRankedTensorType:             fn("LiteRtGetRankedTensorType", s32, ptr, ptr),
		GetUnrankedTensorType:           fn("LiteRtGetUnrankedTensorType", s32, ptr, ptr),
		GetQuantizationTypeId:           fn("LiteRtGetQuantizationTypeId", s32, ptr, ptr),
		GetPerTensorQuantization:        fn("LiteRtGetPerTensorQuantization", s32, ptr, ptr),
		GetPerChannelQuantization:       fn("LiteRtGetPerChannelQuantization", s32, ptr, ptr),
		GetBlockWiseQuantization:        fn("LiteRtGetBlockWiseQuantization", s32, ptr, ptr),
		GetTensorWeights:                fn("LiteRtGetTensorWeights", s32, ptr, ptr),
		GetWeightsBytes:                 fn("LiteRtGetWeightsBytes", s32, ptr, ptr, ptr),

		CreateCompiledModel:                           fn("LiteRtCreateCompiledModel", s32, ptr, ptr, ptr, ptr),
		DestroyCompiledModel:                          fn("LiteRtDestroyCompiledModel", void, ptr),
		GetCompiledModelInputBufferRequirements:       fn("LiteRtGetCompiledModelInputBufferRequirements", s32, ptr, u64, u64, ptr),
		GetCompiledModelOutputBufferRequirements:      fn("LiteRtGetCompiledModelOutputBufferRequirements", s32, ptr, u64, u64, ptr),
		GetCompiledModelInputTensorLayout:             fn("LiteRtGetCompiledModelInputTensorLayout", s32, ptr, u64, u64, ptr),
		GetCompiledModelOutputTensorLayouts:           fn("LiteRtGetCompiledModelOutputTensorLayouts", s32, ptr, u64, u64, ptr, u8),
		CompiledModelResizeInputTensor:                fn("LiteRtCompiledModelResizeInputTensor", s32, ptr, u64, u64, ptr, u64),
		CompiledModelResizeInputTensorNonStrict:       fn("LiteRtCompiledModelResizeInputTensorNonStrict", s32, ptr, u64, u64, ptr, u64),
		RunCompiledModel:                              fn("LiteRtRunCompiledModel", s32, ptr, u64, u64, ptr, u64, ptr),
		RunCompiledModelAsync:                         fn("LiteRtRunCompiledModelAsync", s32, ptr, u64, u64, ptr, u64, ptr, ptr),
		RunCompiledModelWithOptions:                   fn("LiteRtRunCompiledModelWithOptions", s32, ptr, u64, u64, ptr, u64, ptr, ptr),
		RunCompiledModelAsyncWithOptions:              fn("LiteRtRunCompiledModelAsyncWithOptions", s32, ptr, u64, u64, ptr, u64, ptr, ptr, ptr),
		SetCompiledModelCancellationFunction:          fn("LiteRtSetCompiledModelCancellationFunction", s32, ptr, ptr, ptr),
		GetCompiledModelLastInferenceDuration:         fn("LiteRtGetCompiledModelLastInferenceDuration", s32, ptr, ptr),
		CompiledModelIsFullyAccelerated:               fn("LiteRtCompiledModelIsFullyAccelerated", s32, ptr, ptr),
		CompiledModelIsNonCpuFullyAccelerated:         fn("LiteRtCompiledModelIsNonCpuFullyAccelerated", s32, ptr, ptr),
		CompiledModelGetDelegationMetrics:             fn("LiteRtCompiledModelGetDelegationMetrics", s32, ptr, ptr),
		GetDelegationMetricsTotalNodeCount:            fn("LiteRtGetDelegationMetricsTotalNodeCount", s32, ptr, ptr),
		GetNumDelegationMetricsAccelerators:           fn("LiteRtGetNumDelegationMetricsAccelerators", s32, ptr, ptr),
		GetDelegationMetricsAccelerator:               fn("LiteRtGetDelegationMetricsAccelerator", s32, ptr, u64, ptr),
		GetAcceleratorDelegationMetricsName:           fn("LiteRtGetAcceleratorDelegationMetricsName", s32, ptr, ptr),
		GetAcceleratorDelegationMetricsHardwareType:   fn("LiteRtGetAcceleratorDelegationMetricsHardwareType", s32, ptr, ptr),
		GetAcceleratorDelegationMetricsDelegatedCount: fn("LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount", s32, ptr, ptr),
		GetAcceleratorDelegationMetricsPartitionCount: fn("LiteRtGetAcceleratorDelegationMetricsPartitionCount", s32, ptr, ptr),
		CompiledModelGetProfiler:                      fn("LiteRtCompiledModelGetProfiler", s32, ptr, ptr),
		CompiledModelStartMetricsCollection:           fn("LiteRtCompiledModelStartMetricsCollection", s32, ptr, s32),
		CompiledModelStopMetricsCollection:            fn("LiteRtCompiledModelStopMetricsCollection", s32, ptr, ptr),
		CompiledModelSetDispatchAnnotation:            fn("LiteRtCompiledModelSetDispatchAnnotation", s32, ptr, u64, ptr, ptr),
		CompiledModelGetDispatchAnnotation:            fn("LiteRtCompiledModelGetDispatchAnnotation", s32, ptr, u64, ptr, ptr),
		CompiledModelRemoveDispatchAnnotation:         fn("LiteRtCompiledModelRemoveDispatchAnnotation", s32, ptr, u64, ptr),
		CompiledModelClearErrors:                      fn("LiteRtCompiledModelClearErrors", s32, ptr),
		CompiledModelGetErrorMessages:                 fn("LiteRtCompiledModelGetErrorMessages", s32, ptr, ptr),

		CreateMetrics:  fn("LiteRtCreateMetrics", s32, ptr),
		GetNumMetrics:  fn("LiteRtGetNumMetrics", s32, ptr, ptr),
		GetMetric:      fn("LiteRtGetMetric", s32, ptr, s32, ptr),
		DestroyMetrics: fn("LiteRtDestroyMetrics", void, ptr),
		AppendMetric:   fn("LiteRtAppendMetric", s32, ptr, ptr),

		CreateProfiler:                fn("LiteRtCreateProfiler", s32, s32, ptr),
		DestroyProfiler:               fn("LiteRtDestroyProfiler", void, ptr),
		StartProfiler:                 fn("LiteRtStartProfiler", s32, ptr),
		StopProfiler:                  fn("LiteRtStopProfiler", s32, ptr),
		ResetProfiler:                 fn("LiteRtResetProfiler", s32, ptr),
		SetProfilerCurrentEventSource: fn("LiteRtSetProfilerCurrentEventSource", s32, ptr, s32),
		GetNumProfilerEvents:          fn("LiteRtGetNumProfilerEvents", s32, ptr, ptr),
		GetProfilerEvents:             fn("LiteRtGetProfilerEvents", s32, ptr, s32, ptr),
		GetProfileSummary:             fn("LiteRtGetProfileSummary", s32, ptr, ptr, ptr),

		GetNumTensorBufferRequirementsSupportedTypes: fn("LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes", s32, ptr, ptr),
		GetTensorBufferRequirementsSupportedType:     fn("LiteRtGetTensorBufferRequirementsSupportedTensorBufferType", s32, ptr, s32, ptr),
		GetTensorBufferRequirementsBufferSize:        fn("LiteRtGetTensorBufferRequirementsBufferSize", s32, ptr, ptr),
		GetTensorBufferRequirementsAlignment:         fn("LiteRtGetTensorBufferRequirementsAlignment", s32, ptr, ptr),
		CreateManagedTensorBuffer:                    fn("LiteRtCreateManagedTensorBuffer", s32, ptr, s32, ptr, u64, ptr),
		CreateManagedTensorBufferFromRequirements:    fn("LiteRtCreateManagedTensorBufferFromRequirements", s32, ptr, ptr, ptr, ptr),
		CreateTensorBufferFromHostMemory:             fn("LiteRtCreateTensorBufferFromHostMemory", s32, ptr, ptr, u64, ptr, ptr),
		GetTensorBufferHostMemory:                    fn("LiteRtGetTensorBufferHostMemory", s32, ptr, ptr),
		CreateTensorBufferFromDmaBufBuffer:           fn("LiteRtCreateTensorBufferFromDmaBufBuffer", s32, ptr, ptr, s32, u64, u64, ptr, ptr),
		GetTensorBufferDmaBufBuffer:                  fn("LiteRtGetTensorBufferDmaBufBuffer", s32, ptr, ptr, ptr),
		CreateTensorBufferFromOpenClMemory:           fn("LiteRtCreateTensorBufferFromOpenClMemory", s32, ptr, ptr, s32, ptr, u64, ptr, ptr),
		GetTensorBufferOpenClMemory:                  fn("LiteRtGetTensorBufferOpenClMemory", s32, ptr, ptr),
		CreateTensorBufferFromCustomHandle:           fn("LiteRtCreateTensorBufferFromCustomHandle", s32, ptr, ptr, s32, ptr, u64, ptr),
		GetTensorBufferCustomTensorBufferHandle:      fn("LiteRtGetTensorBufferCustomTensorBufferHandle", s32, ptr, ptr),
		CreateTensorBufferFromGlBuffer:               fn("LiteRtCreateTensorBufferFromGlBuffer", s32, ptr, ptr, u32, u32, u64, u64, ptr, ptr),
		GetTensorBufferGlBuffer:                      fn("LiteRtGetTensorBufferGlBuffer", s32, ptr, ptr, ptr, ptr, ptr),
		CreateTensorBufferFromGlTexture:              fn("LiteRtCreateTensorBufferFromGlTexture", s32, ptr, ptr, u32, u32, u32, u64, s32, ptr, ptr),
		GetTensorBufferGlTexture:                     fn("LiteRtGetTensorBufferGlTexture", s32, ptr, ptr, ptr, ptr, ptr, ptr),
		CreateTensorBufferFromWebGpuBuffer:           fn("LiteRtCreateTensorBufferFromWebGpuBuffer", s32, ptr, ptr, s32, ptr, u64, ptr, ptr),
		GetTensorBufferWebGpuBuffer:                  fn("LiteRtGetTensorBufferWebGpuBuffer", s32, ptr, ptr),
		CreateTensorBufferFromWebGpuTexture:          fn("LiteRtCreateTensorBufferFromWebGpuTexture", s32, ptr, ptr, ptr, u64, ptr, ptr),
		CreateTensorBufferFromMetalMemory:            fn("LiteRtCreateTensorBufferFromMetalMemory", s32, ptr, ptr, s32, ptr, u64, ptr, ptr),
		GetTensorBufferMetalMemory:                   fn("LiteRtGetTensorBufferMetalMemory", s32, ptr, ptr),
		GetTensorBufferVulkanMemory:                  fn("LiteRtGetTensorBufferVulkanMemory", s32, ptr, ptr),
		DuplicateTensorBuffer:                        fn("LiteRtDuplicateTensorBuffer", s32, ptr),
		GetTensorBufferType:                          fn("LiteRtGetTensorBufferType", s32, ptr, ptr),
		GetTensorBufferTensorType:                    fn("LiteRtGetTensorBufferTensorType", s32, ptr, ptr),
		GetTensorBufferSize:                          fn("LiteRtGetTensorBufferSize", s32, ptr, ptr),
		GetTensorBufferPackedSize:                    fn("LiteRtGetTensorBufferPackedSize", s32, ptr, ptr),
		GetTensorBufferOffset:                        fn("LiteRtGetTensorBufferOffset", s32, ptr, ptr),
		LockTensorBuffer:                             fn("LiteRtLockTensorBuffer", s32, ptr, ptr, s32),
		UnlockTensorBuffer:                           fn("LiteRtUnlockTensorBuffer", s32, ptr),
		ClearTensorBuffer:                            fn("LiteRtClearTensorBuffer", s32, ptr),
		HasTensorBufferEvent:                         fn("LiteRtHasTensorBufferEvent", s32, ptr, ptr),
		GetTensorBufferEvent:                         fn("LiteRtGetTensorBufferEvent", s32, ptr, ptr),
		SetTensorBufferEvent:                         fn("LiteRtSetTensorBufferEvent", s32, ptr, ptr),
		ClearTensorBufferEvent:                       fn("LiteRtClearTensorBufferEvent", s32, ptr),
		DestroyTensorBuffer:                          fn("LiteRtDestroyTensorBuffer", void, ptr),
		CreateEventFromSyncFenceFd:                   fn("LiteRtCreateEventFromSyncFenceFd", s32, ptr, s32, u8, ptr),
		CreateEventFromOpenClEvent:                   fn("LiteRtCreateEventFromOpenClEvent", s32, ptr, ptr, ptr),
		CreateEventFromEglSyncFence:                  fn("LiteRtCreateEventFromEglSyncFence", s32, ptr, ptr, ptr),
		CreateManagedEvent:                           fn("LiteRtCreateManagedEvent", s32, ptr, s32, ptr),
		GetEventEventType:                            fn("LiteRtGetEventEventType", s32, ptr, ptr),
		GetEventSyncFenceFd:                          fn("LiteRtGetEventSyncFenceFd", s32, ptr, ptr),
		GetEventOpenClEvent:                          fn("LiteRtGetEventOpenClEvent", s32, ptr, ptr),
		GetEventEglSync:                              fn("LiteRtGetEventEglSync", s32, ptr, ptr),
		GetEventCustomNativeEvent:                    fn("LiteRtGetEventCustomNativeEvent", s32, ptr, ptr),
		WaitEvent:                                    fn("LiteRtWaitEvent", s32, ptr, s64),
		SignalEvent:                                  fn("LiteRtSignalEvent", s32, ptr),
		IsEventSignaled:                              fn("LiteRtIsEventSignaled", s32, ptr, ptr),
		DupFdEvent:                                   fn("LiteRtDupFdEvent", s32, ptr, ptr),
		DestroyEvent:                                 fn("LiteRtDestroyEvent", void, ptr),
	}
}
