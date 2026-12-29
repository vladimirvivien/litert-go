package litert

import (
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

var (
	opaqueNoopOnce sync.Once
	opaqueNoopPtr  uintptr
)

func getOpaqueNoopFree() uintptr {
	opaqueNoopOnce.Do(func() {
		opaqueNoopPtr = purego.NewCallback(func(uintptr) uintptr { return 0 })
	})
	return opaqueNoopPtr
}

// Options owns compilation and runtime options, opaque option payloads, and
// external tensor bindings.
type Options struct {
	syms         *capi.Symbols
	handle       uintptr
	mu           sync.Mutex
	pin          runtime.Pinner
	retained     [][]byte
	externalPins []*pinnedHostRef
	customOps    []*customOpEntry
	accel        atomic.Int32
	closed       atomic.Bool
}

// NewOptions creates compilation options targeting the specified accelerators.
func NewOptions(accel Accelerator) (*Options, error) {
	syms, err := ensureInit("")
	if err != nil {
		return nil, err
	}
	return newOptionsWithSymbols(syms, accel)
}

func newOptionsWithSymbols(syms *capi.Symbols, accel Accelerator) (*Options, error) {
	if syms == nil {
		return nil, &Error{Op: "NewOptions", Sentinel: ErrClosed}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	var handle uintptr
	st, callErr := syms.CreateOptions.CallStatus(&pin, capi.Out(&pin, &handle))
	if err := statusErr("LiteRtCreateOptions", st, callErr); err != nil {
		return nil, err
	}

	opts := &Options{syms: syms, handle: handle}
	trackHandle(opts)
	if err := opts.SetHardwareAccelerators(accel); err != nil {
		_ = opts.Close()
		return nil, err
	}
	return opts, nil
}

func (o *Options) valid() bool {
	return o != nil && !o.closed.Load() && o.handle != 0 && o.syms != nil
}

// SetHardwareAccelerators updates the target hardware accelerators bitmask.
func (o *Options) SetHardwareAccelerators(accel Accelerator) error {
	if o == nil {
		return ErrClosed
	}
	o.mu.Lock()
	defer o.mu.Unlock()

	if !o.valid() {
		return ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := o.handle
	a := int32(accel)
	st, callErr := o.syms.SetOptionsHardwareAccelerators.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &a),
	)
	if err := statusErr("LiteRtSetOptionsHardwareAccelerators", st, callErr); err != nil {
		return err
	}
	o.accel.Store(a)
	return nil
}

// HardwareAccelerators returns the configured hardware accelerators bitmask.
func (o *Options) HardwareAccelerators() (Accelerator, error) {
	if !o.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := o.handle
	var out int32
	st, callErr := o.syms.GetOptionsHardwareAccelerators.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtGetOptionsHardwareAccelerators", st, callErr); err != nil {
		return 0, err
	}
	return Accelerator(out), nil
}

// AddOpaqueOption attaches a typed opaque payload under identifier. The
// identifier and payload bytes are pinned and owned by Options until Close.
func (o *Options) AddOpaqueOption(identifier, payload string) error {
	if o == nil {
		return ErrClosed
	}
	o.mu.Lock()
	defer o.mu.Unlock()

	if !o.valid() {
		return ErrClosed
	}
	if identifier == "" {
		return &Error{Op: "AddOpaqueOption", Sentinel: ErrInvalidArgument, Msg: "empty identifier"}
	}

	idBytes := capi.CBytes(identifier)
	payloadBytes := capi.CBytes(payload)

	var callPin runtime.Pinner
	defer callPin.Unpin()
	callPin.Pin(&idBytes[0])
	callPin.Pin(&payloadBytes[0])

	idPtr := unsafe.Pointer(&idBytes[0])
	payloadPtr := unsafe.Pointer(&payloadBytes[0])
	destructor := getOpaqueNoopFree()
	var opaque uintptr

	st, callErr := o.syms.CreateOpaqueOptions.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &idPtr),
		capi.Ptr(&callPin, &payloadPtr),
		capi.Ptr(&callPin, &destructor),
		capi.Out(&callPin, &opaque),
	)
	if err := statusErr("LiteRtCreateOpaqueOptions", st, callErr); err != nil {
		return err
	}

	h := o.handle
	st, callErr = o.syms.AddOpaqueOptions.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &h),
		capi.Ptr(&callPin, &opaque),
	)
	if err := statusErr("LiteRtAddOpaqueOptions", st, callErr); err != nil {
		// Ownership was not transferred on failure; clean up created opaque option.
		_ = o.syms.DestroyOpaqueOptions.CallVoid(capi.Ptr(&callPin, &opaque))
		return err
	}

	o.pin.Pin(&idBytes[0])
	o.pin.Pin(&payloadBytes[0])
	o.retained = append(o.retained, idBytes, payloadBytes)
	return nil
}

// AddExternalTensorBinding binds caller-owned host memory data to tensorName
// inside signatureName. The backing slice remains pinned until this Options and
// any CompiledModel created from it are closed.
func (o *Options) AddExternalTensorBinding(signatureName, tensorName string, data []byte) error {
	if o == nil {
		return ErrClosed
	}
	o.mu.Lock()
	defer o.mu.Unlock()

	if !o.valid() {
		return ErrClosed
	}
	if tensorName == "" {
		return &Error{Op: "AddExternalTensorBinding", Sentinel: ErrInvalidArgument, Msg: "empty tensor name"}
	}
	if len(data) == 0 || len(data) > math.MaxInt32 {
		return &Error{Op: "AddExternalTensorBinding", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid external binding byte length %d", len(data))}
	}

	sigRef := newPinnedHostRef(capi.CBytes(signatureName))
	nameRef := newPinnedHostRef(capi.CBytes(tensorName))
	dataRef := newPinnedHostRef(data)

	var callPin runtime.Pinner
	defer callPin.Unpin()

	h := o.handle
	sigPtr := unsafe.Pointer(&sigRef.data[0])
	namePtr := unsafe.Pointer(&nameRef.data[0])
	dataPtr := unsafe.Pointer(&dataRef.data[0])
	sz := int32(len(data))

	st, callErr := o.syms.AddExternalTensorBinding.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &h),
		capi.Ptr(&callPin, &sigPtr),
		capi.Ptr(&callPin, &namePtr),
		capi.Ptr(&callPin, &dataPtr),
		capi.Ptr(&callPin, &sz),
	)
	if err := statusErr("LiteRtAddExternalTensorBinding", st, callErr); err != nil {
		sigRef.release()
		nameRef.release()
		dataRef.release()
		return err
	}
	o.externalPins = append(o.externalPins, sigRef, nameRef, dataRef)
	return nil
}

func (o *Options) retainExternalPinsLocked() []*pinnedHostRef {
	if o == nil || o.closed.Load() || len(o.externalPins) == 0 {
		return nil
	}
	out := make([]*pinnedHostRef, len(o.externalPins))
	for i, ref := range o.externalPins {
		ref.retain()
		out[i] = ref
	}
	return out
}

// Close destroys the Options handle and unpins retained option payloads.
func (o *Options) Close() error {
	if o == nil {
		return nil
	}
	o.mu.Lock()
	if o.closed.Swap(true) {
		o.mu.Unlock()
		return nil
	}
	h := o.handle
	syms := o.syms
	extPins := o.externalPins
	o.externalPins = nil
	customOps := o.customOps
	o.customOps = nil
	o.mu.Unlock()

	untrackHandle(o)

	var err error
	if h != 0 && syms != nil {
		var pin runtime.Pinner
		hh := h
		err = statusErr("LiteRtDestroyOptions", 0, syms.DestroyOptions.CallVoid(capi.Ptr(&pin, &hh)))
		pin.Unpin()
	}

	o.mu.Lock()
	o.pin.Unpin()
	o.retained = nil
	o.mu.Unlock()

	for _, ref := range extPins {
		ref.release()
	}
	for _, entry := range customOps {
		entry.release()
	}
	return err
}

// CPUKernelMode selects how CPU operations execute.
type CPUKernelMode string

const (
	KernelDelegate  CPUKernelMode = "delegate"
	KernelBuiltin   CPUKernelMode = "builtin"
	KernelReference CPUKernelMode = "reference"
)

// CPUOptions configures the XNNPACK/CPU accelerator opaque payload ("xnnpack").
type CPUOptions struct {
	KernelMode                  CPUKernelMode
	EnableYNNPACK               *bool
	NumThreads                  int
	Flags                       *uint32
	HintSingleDelegate          *bool
	WeightCachePath             string
	WeightCacheFileDesc         *int
	YNNPACKStaticShape          *bool
	YNNPACKFastMath             *bool
	YNNPACKConsistentArithmetic *bool
	YNNPACKNoExcessPrecision    *bool
}

// Validate verifies CPUOptions constraints.
func (c CPUOptions) Validate() error {
	if c.KernelMode != "" && c.KernelMode != KernelDelegate && c.KernelMode != KernelBuiltin && c.KernelMode != KernelReference {
		return &Error{Op: "CPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid kernel mode %q", c.KernelMode)}
	}
	if c.NumThreads < 0 {
		return &Error{Op: "CPUOptions", Sentinel: ErrInvalidArgument, Msg: "num_threads cannot be negative"}
	}
	if c.WeightCachePath != "" && c.WeightCacheFileDesc != nil {
		return &Error{Op: "CPUOptions", Sentinel: ErrInvalidArgument, Msg: "cannot set both WeightCachePath and WeightCacheFileDesc"}
	}
	if err := validateTOMLString("CPUOptions", "weight_cache_file_path", c.WeightCachePath); err != nil {
		return err
	}
	if c.WeightCacheFileDesc != nil && *c.WeightCacheFileDesc < 0 {
		return &Error{Op: "CPUOptions", Sentinel: ErrInvalidArgument, Msg: "weight_cache_file_descriptor cannot be negative"}
	}
	return nil
}

// ToTOML serializes CPUOptions using LiteRT's "xnnpack" TOML schema.
func (c CPUOptions) ToTOML() (string, error) {
	if err := c.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLString(&b, "kernel_mode", string(c.KernelMode))
	writeTOMLBool(&b, "enable_ynnpack", c.EnableYNNPACK)
	if c.NumThreads > 0 {
		fmt.Fprintf(&b, "num_threads = %d\n", c.NumThreads)
	}
	if c.Flags != nil {
		fmt.Fprintf(&b, "flags = %d\n", *c.Flags)
	}
	writeTOMLBool(&b, "hint_fully_delegated_to_single_delegate", c.HintSingleDelegate)
	writeTOMLString(&b, "weight_cache_file_path", c.WeightCachePath)
	if c.WeightCacheFileDesc != nil {
		fmt.Fprintf(&b, "weight_cache_file_descriptor = %d\n", *c.WeightCacheFileDesc)
	}
	writeTOMLBool(&b, "ynnpack_static_shape", c.YNNPACKStaticShape)
	writeTOMLBool(&b, "ynnpack_fast_math", c.YNNPACKFastMath)
	writeTOMLBool(&b, "ynnpack_consistent_arithmetic", c.YNNPACKConsistentArithmetic)
	writeTOMLBool(&b, "ynnpack_no_excess_precision", c.YNNPACKNoExcessPrecision)
	return b.String(), nil
}

// AddCPUOptions attaches validated CPU options under identifier "xnnpack".
func (o *Options) AddCPUOptions(cfg CPUOptions) error {
	if !o.valid() {
		return ErrClosed
	}
	toml, err := cfg.ToTOML()
	if err != nil {
		return err
	}
	if toml == "" {
		return nil
	}
	return o.AddOpaqueOption("xnnpack", toml)
}

// GPUBackend selects a GPU execution backend.
type GPUBackend int

const (
	GPUBackendAutomatic GPUBackend = 0
	GPUBackendOpenCL    GPUBackend = 1
	GPUBackendWebGPU    GPUBackend = 2
	GPUBackendOpenGL    GPUBackend = 3
)

// GPUPrecision selects delegate floating-point precision.
type GPUPrecision int

const (
	GPUPrecisionDefault           GPUPrecision = 0
	GPUPrecisionFP16              GPUPrecision = 1
	GPUPrecisionFP32              GPUPrecision = 2
	GPUPrecisionFP16WithFP32Accum GPUPrecision = 3
)

// GPUPriority selects GPU queue priority.
type GPUPriority int

const (
	GPUPriorityDefault GPUPriority = 0
	GPUPriorityLow     GPUPriority = 1
	GPUPriorityNormal  GPUPriority = 2
	GPUPriorityHigh    GPUPriority = 3
)

// GPUWaitType selects synchronous wait behavior.
type GPUWaitType int

const (
	GPUWaitDefault   GPUWaitType = 0
	GPUWaitPassive   GPUWaitType = 1
	GPUWaitActive    GPUWaitType = 2
	GPUWaitDoNotWait GPUWaitType = 3
)

// GPUBufferStorageType selects delegate storage preference.
type GPUBufferStorageType int

const (
	GPUStorageDefault   GPUBufferStorageType = 0
	GPUStorageBuffer    GPUBufferStorageType = 1
	GPUStorageTexture2D GPUBufferStorageType = 2
)

// GPUOptions configures the GPU accelerator opaque payload ("gpu_options").
type GPUOptions struct {
	Backend                         *GPUBackend
	Precision                       *GPUPrecision
	Priority                        *GPUPriority
	WaitType                        *GPUWaitType
	BufferStorageType               *GPUBufferStorageType
	ConstantTensorsSharing          *bool
	InfiniteFloatCapping            *bool
	BenchmarkMode                   *bool
	AllowSrcQuantizedFcConvOps      *bool
	HintWaitingForCompletion        *bool
	KernelBatchSize                 *int
	PreferTextureWeights            *bool
	SerializationDir                string
	ModelCacheKey                   string
	SerializeProgramCache           *bool
	CacheCompiledProgramsOnly       *bool
	SerializeExternalTensors        *bool
	ExternalTensorsMode             *bool
	ExternalTensorPatterns          []string
	MadviseOriginalSharedTensors    *bool
	DisableShaderOptimization       *bool
	NumStepsCommandBufferPrep       *int
	UseMetalArgumentBuffers         *bool
	EnableMetalResidencySet         *bool
	PreferredDeviceSubstr           string
	HintSingleDelegate              *bool
	NumThreadsToUpload              *int
	NumThreadsToCompile             *int
	ConvertWeightsOnGPU             *bool
	WaitForWeightsConversion        *bool
	ProgramCacheFD                  *int
	WeightCacheFD                   *int
	BufferStorageTensorPatterns     []string
	UseIRModel                      *bool
	EnableFastTuning                *bool
	EnableOpProfiling               *bool
	EnableOpProfilingDetailedReport *bool
	DebugDelegatePartition          *bool
	DebugFirstDelegateNodeIndex     *int
	DebugLastDelegateNodeIndex      *int
	PartitionOnly                   *bool
}

// Validate checks GPUOptions constraints.
func (g GPUOptions) Validate() error {
	if g.Backend != nil && (*g.Backend < GPUBackendAutomatic || *g.Backend > GPUBackendOpenGL) {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid GPU backend %d", *g.Backend)}
	}
	if g.Precision != nil && (*g.Precision < GPUPrecisionDefault || *g.Precision > GPUPrecisionFP16WithFP32Accum) {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid GPU precision %d", *g.Precision)}
	}
	if g.Priority != nil && (*g.Priority < GPUPriorityDefault || *g.Priority > GPUPriorityHigh) {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid GPU priority %d", *g.Priority)}
	}
	if g.WaitType != nil && (*g.WaitType < GPUWaitDefault || *g.WaitType > GPUWaitDoNotWait) {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid GPU wait_type %d", *g.WaitType)}
	}
	if g.BufferStorageType != nil && (*g.BufferStorageType < GPUStorageDefault || *g.BufferStorageType > GPUStorageTexture2D) {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid GPU buffer_storage_type %d", *g.BufferStorageType)}
	}
	if g.KernelBatchSize != nil && *g.KernelBatchSize < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "kernel_batch_size cannot be negative"}
	}
	if g.NumStepsCommandBufferPrep != nil && *g.NumStepsCommandBufferPrep < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "num_steps_of_command_buffer_preparations cannot be negative"}
	}
	if g.NumThreadsToUpload != nil && *g.NumThreadsToUpload < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "num_threads_to_upload cannot be negative"}
	}
	if g.NumThreadsToCompile != nil && *g.NumThreadsToCompile < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "num_threads_to_compile cannot be negative"}
	}
	if g.ProgramCacheFD != nil && *g.ProgramCacheFD < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "program_cache_fd cannot be negative"}
	}
	if g.WeightCacheFD != nil && *g.WeightCacheFD < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "weight_cache_fd cannot be negative"}
	}
	if g.DebugFirstDelegateNodeIndex != nil && *g.DebugFirstDelegateNodeIndex < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "debug_first_delegate_node_index cannot be negative"}
	}
	if g.DebugLastDelegateNodeIndex != nil && *g.DebugLastDelegateNodeIndex < 0 {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "debug_last_delegate_node_index cannot be negative"}
	}
	if g.DebugFirstDelegateNodeIndex != nil && g.DebugLastDelegateNodeIndex != nil && *g.DebugFirstDelegateNodeIndex > *g.DebugLastDelegateNodeIndex {
		return &Error{Op: "GPUOptions", Sentinel: ErrInvalidArgument, Msg: "debug_first_delegate_node_index cannot exceed debug_last_delegate_node_index"}
	}
	if err := validateTOMLString("GPUOptions", "serialization_dir", g.SerializationDir); err != nil {
		return err
	}
	if err := validateTOMLString("GPUOptions", "model_cache_key", g.ModelCacheKey); err != nil {
		return err
	}
	if err := validateTOMLString("GPUOptions", "preferred_device_substr", g.PreferredDeviceSubstr); err != nil {
		return err
	}
	if err := validateTOMLStringSlice("GPUOptions", "external_tensor_patterns", g.ExternalTensorPatterns); err != nil {
		return err
	}
	return validateTOMLStringSlice("GPUOptions", "buffer_storage_tensor_patterns", g.BufferStorageTensorPatterns)
}

// ToTOML serializes GPUOptions using LiteRT's "gpu_options" TOML schema.
func (g GPUOptions) ToTOML() (string, error) {
	if err := g.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLBool(&b, "enable_constant_tensors_sharing", g.ConstantTensorsSharing)
	writeTOMLBool(&b, "enable_infinite_float_capping", g.InfiniteFloatCapping)
	writeTOMLBool(&b, "benchmark_mode", g.BenchmarkMode)
	writeTOMLBool(&b, "allow_src_quantized_fc_conv_ops", g.AllowSrcQuantizedFcConvOps)
	writeTOMLBool(&b, "hint_waiting_for_completion", g.HintWaitingForCompletion)
	writeTOMLInt(&b, "kernel_batch_size", g.KernelBatchSize)
	writeTOMLEnum(&b, "precision", g.Precision)
	writeTOMLEnum(&b, "buffer_storage_type", g.BufferStorageType)
	writeTOMLBool(&b, "prefer_texture_weights", g.PreferTextureWeights)
	writeTOMLString(&b, "serialization_dir", g.SerializationDir)
	writeTOMLString(&b, "model_cache_key", g.ModelCacheKey)
	writeTOMLBool(&b, "serialize_program_cache", g.SerializeProgramCache)
	writeTOMLBool(&b, "serialize_external_tensors", g.SerializeExternalTensors)
	writeTOMLBool(&b, "external_tensors_mode", g.ExternalTensorsMode)
	writeTOMLStringArray(&b, "external_tensor_patterns", g.ExternalTensorPatterns)
	writeTOMLEnum(&b, "backend", g.Backend)
	writeTOMLEnum(&b, "priority", g.Priority)
	writeTOMLBool(&b, "madvise_original_shared_tensors", g.MadviseOriginalSharedTensors)
	writeTOMLInt(&b, "num_steps_of_command_buffer_preparations", g.NumStepsCommandBufferPrep)
	writeTOMLBool(&b, "use_metal_argument_buffers", g.UseMetalArgumentBuffers)
	writeTOMLBool(&b, "enable_metal_residency_set", g.EnableMetalResidencySet)
	writeTOMLEnum(&b, "wait_type", g.WaitType)
	writeTOMLString(&b, "preferred_device_substr", g.PreferredDeviceSubstr)
	writeTOMLBool(&b, "hint_fully_delegated_to_single_delegate", g.HintSingleDelegate)
	writeTOMLInt(&b, "num_threads_to_upload", g.NumThreadsToUpload)
	writeTOMLInt(&b, "num_threads_to_compile", g.NumThreadsToCompile)
	writeTOMLBool(&b, "convert_weights_on_gpu", g.ConvertWeightsOnGPU)
	writeTOMLBool(&b, "wait_for_weights_conversion_complete", g.WaitForWeightsConversion)
	writeTOMLBool(&b, "disable_shader_optimization", g.DisableShaderOptimization)
	writeTOMLInt(&b, "program_cache_fd", g.ProgramCacheFD)
	writeTOMLInt(&b, "weight_cache_fd", g.WeightCacheFD)
	writeTOMLBool(&b, "cache_only_compiled_programs", g.CacheCompiledProgramsOnly)
	writeTOMLStringArray(&b, "buffer_storage_tensor_patterns", g.BufferStorageTensorPatterns)
	writeTOMLBool(&b, "use_ir_model", g.UseIRModel)
	writeTOMLBool(&b, "enable_fast_tuning", g.EnableFastTuning)
	writeTOMLBool(&b, "enable_op_profiling", g.EnableOpProfiling)
	writeTOMLBool(&b, "enable_op_profiling_detailed_report", g.EnableOpProfilingDetailedReport)
	writeTOMLBool(&b, "debug_delegate_partition", g.DebugDelegatePartition)
	writeTOMLInt(&b, "debug_first_delegate_node_index", g.DebugFirstDelegateNodeIndex)
	writeTOMLInt(&b, "debug_last_delegate_node_index", g.DebugLastDelegateNodeIndex)
	writeTOMLBool(&b, "partition_only", g.PartitionOnly)
	return b.String(), nil
}

// AddGPUOptions attaches validated GPU options under identifier "gpu_options".
func (o *Options) AddGPUOptions(cfg GPUOptions) error {
	if !o.valid() {
		return ErrClosed
	}
	toml, err := cfg.ToTOML()
	if err != nil {
		return err
	}
	if toml == "" {
		return nil
	}
	return o.AddOpaqueOption("gpu_options", toml)
}

// ErrorReporterMode selects how CompiledModel collects diagnostic messages.
type ErrorReporterMode int

const (
	ErrorReporterNone   ErrorReporterMode = 0
	ErrorReporterStderr ErrorReporterMode = 1
	ErrorReporterBuffer ErrorReporterMode = 2
)

// RuntimeOptions configures general runtime behavior ("runtime_options_string").
type RuntimeOptions struct {
	EnableProfiling                *bool
	ErrorReporterMode              *ErrorReporterMode
	CompressQuantizationZeroPoints *bool
	DisableDelegateClustering      *bool
	SelectedSignatures             []string
}

// Validate checks RuntimeOptions constraints.
func (r RuntimeOptions) Validate() error {
	if r.ErrorReporterMode != nil && (*r.ErrorReporterMode < ErrorReporterNone || *r.ErrorReporterMode > ErrorReporterBuffer) {
		return &Error{Op: "RuntimeOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid error reporter mode %d", *r.ErrorReporterMode)}
	}
	if len(r.SelectedSignatures) > 0 {
		seen := make(map[string]struct{}, len(r.SelectedSignatures))
		for _, key := range r.SelectedSignatures {
			if key == "" {
				return &Error{Op: "RuntimeOptions", Sentinel: ErrInvalidArgument, Msg: "selected_signature_keys entry cannot be empty"}
			}
			if err := validateTOMLString("RuntimeOptions", "selected_signature_keys", key); err != nil {
				return err
			}
			if _, dup := seen[key]; dup {
				return &Error{Op: "RuntimeOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("duplicate selected_signature_keys entry %q", key)}
			}
			seen[key] = struct{}{}
		}
	}
	return nil
}

// ToTOML serializes RuntimeOptions using LiteRT's "runtime_options_string" schema.
func (r RuntimeOptions) ToTOML() (string, error) {
	if err := r.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLBool(&b, "enable_profiling", r.EnableProfiling)
	writeTOMLEnum(&b, "error_reporter_mode", r.ErrorReporterMode)
	writeTOMLBool(&b, "compress_quantization_zero_points", r.CompressQuantizationZeroPoints)
	writeTOMLBool(&b, "disable_delegate_clustering", r.DisableDelegateClustering)
	writeTOMLStringArray(&b, "selected_signature_keys", r.SelectedSignatures)
	return b.String(), nil
}

// AddRuntimeOptions attaches runtime options under "runtime_options_string".
func (o *Options) AddRuntimeOptions(cfg RuntimeOptions) error {
	if !o.valid() {
		return ErrClosed
	}
	toml, err := cfg.ToTOML()
	if err != nil {
		return err
	}
	if toml == "" {
		return nil
	}
	return o.AddOpaqueOption("runtime_options_string", toml)
}

func writeTOMLBool(b *strings.Builder, key string, v *bool) {
	if v != nil {
		fmt.Fprintf(b, "%s = %t\n", key, *v)
	}
}

func writeTOMLInt(b *strings.Builder, key string, v *int) {
	if v != nil {
		fmt.Fprintf(b, "%s = %d\n", key, *v)
	}
}

func writeTOMLInt32(b *strings.Builder, key string, v *int32) {
	if v != nil {
		fmt.Fprintf(b, "%s = %d\n", key, *v)
	}
}

func writeTOMLUint32(b *strings.Builder, key string, v *uint32) {
	if v != nil {
		fmt.Fprintf(b, "%s = %d\n", key, *v)
	}
}

func writeTOMLEnum[T ~int](b *strings.Builder, key string, v *T) {
	if v != nil {
		fmt.Fprintf(b, "%s = %d\n", key, int(*v))
	}
}

func writeTOMLString(b *strings.Builder, key, v string) {
	if v != "" {
		fmt.Fprintf(b, "%s = %s\n", key, tomlQuote(v))
	}
}

func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	return new(*p)
}

// validateTOMLKey enforces LiteRT's OptionsEncoder key constraints.
func validateTOMLKey(op, field, key string) error {
	if key == "" {
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("%s key cannot be empty", field),
		}
	}
	if strings.ContainsAny(key, "=\n\r \t#\x00") {
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("%s key %q contains unsupported character", field, key),
		}
	}
	return nil
}

// validateTOMLString enforces LiteRT's flat option wire format constraints:
// backslashes are passed through literally for Windows paths, while quotes,
// newlines, carriage returns, and NUL bytes are rejected because the runtime
// TOML decoder does not unescape sequences.
func validateTOMLString(op, key, v string) error {
	if strings.ContainsAny(v, "\"\n\r\x00") {
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("%s contains unsupported character (quote, newline, carriage return, or NUL)", key),
		}
	}
	return nil
}

func validateTOMLStringSlice(op, key string, vals []string) error {
	for _, v := range vals {
		if err := validateTOMLString(op, key, v); err != nil {
			return err
		}
	}
	return nil
}

func writeTOMLStringArray(b *strings.Builder, key string, vals []string) {
	if len(vals) == 0 {
		return
	}
	b.WriteString(key)
	b.WriteString(" = [")
	for i, v := range vals {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(tomlQuote(v))
	}
	b.WriteString("]\n")
}

func tomlQuote(s string) string {
	return `"` + s + `"`
}
