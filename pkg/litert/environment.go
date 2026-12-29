package litert

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// EnvOptionTag identifies a LiteRtEnvironment configuration key from
// litert/c/litert_environment_options.h (2.5.0).
type EnvOptionTag int32

const (
	EnvCompilerPluginLibraryDir     EnvOptionTag = 0
	EnvDispatchLibraryDir           EnvOptionTag = 1
	EnvOpenCLDeviceID               EnvOptionTag = 2
	EnvOpenCLPlatformID             EnvOptionTag = 3
	EnvOpenCLContext                EnvOptionTag = 4
	EnvOpenCLCommandQueue           EnvOptionTag = 5
	EnvEGLDisplay                   EnvOptionTag = 6
	EnvEGLContext                   EnvOptionTag = 7
	EnvWebGPUDevice                 EnvOptionTag = 8
	EnvWebGPUQueue                  EnvOptionTag = 9
	EnvMetalDevice                  EnvOptionTag = 10
	EnvMetalCommandQueue            EnvOptionTag = 11
	EnvVulkanEnvironment            EnvOptionTag = 12
	EnvCompilerCacheDir             EnvOptionTag = 18
	EnvWebGPUInstance               EnvOptionTag = 19
	EnvRuntimeLibraryDir            EnvOptionTag = 22
	EnvAutoRegisterAccelerators     EnvOptionTag = 24
	EnvMinLoggerSeverity            EnvOptionTag = 25
	EnvCompilerCacheMaxConfigsModel EnvOptionTag = 26
	EnvCompilerCacheMaxTotalSize    EnvOptionTag = 27
	EnvWebGPUFlushCallback          EnvOptionTag = 29
	EnvVulkanInstance               EnvOptionTag = 32
	EnvVulkanPhysicalDevice         EnvOptionTag = 33
	EnvVulkanDevice                 EnvOptionTag = 34
	EnvVulkanQueue                  EnvOptionTag = 35
	EnvVulkanQueueFamilyIndex       EnvOptionTag = 36
)

// EnvOption configures Environment creation.
type EnvOption struct {
	Tag     EnvOptionTag
	StrVal  string
	IntVal  int64
	BoolVal bool
	PtrVal  uintptr
	Kind    EnvOptionKind
}

// EnvOptionKind selects which field in EnvOption is serialized.
type EnvOptionKind int

const (
	EnvKindString EnvOptionKind = iota
	EnvKindInt
	EnvKindBool
	EnvKindPtr
)

// EnvStringOption builds a string-valued environment option.
func EnvStringOption(tag EnvOptionTag, value string) EnvOption {
	return EnvOption{Tag: tag, StrVal: value, Kind: EnvKindString}
}

// EnvIntOption builds an integer-valued environment option.
func EnvIntOption(tag EnvOptionTag, value int64) EnvOption {
	return EnvOption{Tag: tag, IntVal: value, Kind: EnvKindInt}
}

// EnvBoolOption builds a boolean-valued environment option.
func EnvBoolOption(tag EnvOptionTag, value bool) EnvOption {
	return EnvOption{Tag: tag, BoolVal: value, Kind: EnvKindBool}
}

// EnvPtrOption builds a pointer-valued (AnyTypeVoidPtr) environment option for
// sharing caller-managed external GPU device/queue/context handles. Callers
// retain ownership and must keep the underlying native handles alive until the
// Environment and every Model, CompiledModel, and TensorBuffer derived from it
// are closed.
func EnvPtrOption(tag EnvOptionTag, ptr uintptr) EnvOption {
	return EnvOption{Tag: tag, PtrVal: ptr, Kind: EnvKindPtr}
}

// Environment owns a native LiteRtEnvironment handle and any pinned option
// buffers passed at creation.
type Environment struct {
	syms     *capi.Symbols
	handle   uintptr
	mu       sync.Mutex
	pin      runtime.Pinner
	retained [][]byte
	closed   atomic.Bool
}

// NewEnvironment creates a LiteRtEnvironment with the supplied options.
// When LoadedDir() is non-empty and opts does not specify EnvRuntimeLibraryDir,
// LoadedDir() is automatically supplied so LiteRT can locate co-located
// accelerator libraries without requiring LD_LIBRARY_PATH or DYLD_LIBRARY_PATH.
func NewEnvironment(opts ...EnvOption) (*Environment, error) {
	syms, err := ensureInit("")
	if err != nil {
		return nil, err
	}
	return newEnvironmentWithSymbols(syms, opts...)
}

func hasEnvOption(opts []EnvOption, tag EnvOptionTag) bool {
	for _, o := range opts {
		if o.Tag == tag {
			return true
		}
	}
	return false
}

func withDefaultRuntimeLibraryDir(opts []EnvOption, runtimeDir string) []EnvOption {
	if runtimeDir == "" || hasEnvOption(opts, EnvRuntimeLibraryDir) {
		return opts
	}
	out := make([]EnvOption, 0, len(opts)+1)
	out = append(out, EnvStringOption(EnvRuntimeLibraryDir, runtimeDir))
	out = append(out, opts...)
	return out
}

func newEnvironmentWithSymbols(syms *capi.Symbols, opts ...EnvOption) (*Environment, error) {
	if syms == nil {
		return nil, &Error{Op: "NewEnvironment", Sentinel: ErrClosed}
	}

	opts = withDefaultRuntimeLibraryDir(opts, LoadedDir())
	env := &Environment{syms: syms}
	var callPin runtime.Pinner
	defer callPin.Unpin()

	numOpts := int32(len(opts))
	callPin.Pin(&numOpts)

	var (
		optsPtr unsafe.Pointer
		kept    [][]byte
		buf     []byte
	)
	if len(opts) > 0 {
		vals, k, err := serializeEnvOptions(&callPin, opts)
		if err != nil {
			return nil, err
		}
		encoded, err := capi.EncodeEnvOptions(vals)
		if err != nil {
			return nil, &Error{Op: "NewEnvironment", Sentinel: ErrInvalidArgument, Cause: err}
		}
		kept = k
		buf = encoded
		callPin.Pin(&buf[0])
		optsPtr = unsafe.Pointer(&buf[0])
	}
	callPin.Pin(&optsPtr)

	var handle uintptr
	st, callErr := syms.CreateEnvironment.CallStatus(
		&callPin,
		unsafe.Pointer(&numOpts),
		unsafe.Pointer(&optsPtr),
		capi.Out(&callPin, &handle),
	)
	if err := statusErr("LiteRtCreateEnvironment", st, callErr); err != nil {
		return nil, err
	}
	for _, b := range kept {
		env.pin.Pin(&b[0])
	}
	if len(buf) > 0 {
		env.pin.Pin(&buf[0])
		env.retained = append(env.retained, kept...)
		env.retained = append(env.retained, buf)
	}
	env.handle = handle
	trackHandle(env)
	return env, nil
}

func serializeEnvOptions(pin *runtime.Pinner, opts []EnvOption) ([]capi.EnvOptionValue, [][]byte, error) {
	vals := make([]capi.EnvOptionValue, len(opts))
	var kept [][]byte
	for i, o := range opts {
		v := capi.EnvOptionValue{Tag: int32(o.Tag)}
		switch o.Kind {
		case EnvKindString:
			cs := capi.CBytes(o.StrVal)
			pin.Pin(&cs[0])
			kept = append(kept, cs)
			v.AnyType = capi.AnyTypeString
			v.PtrVal = unsafe.Pointer(&cs[0])
		case EnvKindInt:
			v.AnyType = capi.AnyTypeInt
			v.IntVal = o.IntVal
		case EnvKindBool:
			v.AnyType = capi.AnyTypeBool
			if o.BoolVal {
				v.IntVal = 1
			}
		case EnvKindPtr:
			v.AnyType = capi.AnyTypeVoidPtr
			v.PtrAddr = o.PtrVal
		default:
			return nil, nil, &Error{
				Op:       "EnvOption",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("unknown EnvOptionKind %d", o.Kind),
			}
		}
		vals[i] = v
	}
	return vals, kept, nil
}

func (e *Environment) valid() bool {
	return e != nil && !e.closed.Load() && e.handle != 0 && e.syms != nil
}

// AddOptions applies additional options to an open Environment.
func (e *Environment) AddOptions(overwrite bool, opts ...EnvOption) error {
	if e == nil {
		return ErrClosed
	}
	e.mu.Lock()
	defer e.mu.Unlock()

	if !e.valid() {
		return ErrClosed
	}
	if len(opts) == 0 {
		return nil
	}

	var callPin runtime.Pinner
	defer callPin.Unpin()

	vals, kept, err := serializeEnvOptions(&callPin, opts)
	if err != nil {
		return err
	}
	buf, err := capi.EncodeEnvOptions(vals)
	if err != nil {
		return &Error{Op: "Environment.AddOptions", Sentinel: ErrInvalidArgument, Cause: err}
	}
	callPin.Pin(&buf[0])

	h := e.handle
	numOpts := int32(len(opts))
	optsPtr := unsafe.Pointer(&buf[0])
	var ow uint8
	if overwrite {
		ow = 1
	}
	st, callErr := e.syms.AddEnvironmentOptions.CallStatus(
		&callPin,
		capi.Ptr(&callPin, &h),
		capi.Ptr(&callPin, &numOpts),
		capi.Ptr(&callPin, &optsPtr),
		capi.Ptr(&callPin, &ow),
	)
	if err := statusErr("LiteRtAddEnvironmentOptions", st, callErr); err != nil {
		return err
	}
	for _, b := range kept {
		e.pin.Pin(&b[0])
	}
	e.pin.Pin(&buf[0])
	e.retained = append(e.retained, kept...)
	e.retained = append(e.retained, buf)
	return nil
}

// SupportsFP16 reports whether the runtime environment supports FP16 compute.
func (e *Environment) SupportsFP16() (bool, error) {
	if !e.valid() {
		return false, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var out byte
	st, callErr := e.syms.EnvironmentSupportsFP16.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtEnvironmentSupportsFP16", st, callErr); err != nil {
		return false, err
	}
	return out != 0, nil
}

// HasGPUEnvironment reports whether a shared GPU environment is attached.
func (e *Environment) HasGPUEnvironment() (bool, error) {
	if !e.valid() {
		return false, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var out byte
	if err := e.syms.EnvironmentHasGpuEnvironment.CallVoid(
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &out),
	); err != nil {
		return false, statusErr("LiteRtEnvironmentHasGpuEnvironment", 0, err)
	}
	return out != 0, nil
}

// Accelerators reports the hardware accelerators registered in e along with
// their supported hardware bitmasks. Name and Version are populated when the
// loaded runtime exports those metadata symbols.
func (e *Environment) Accelerators() ([]AcceleratorInfo, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := e.handle
	var count uint64
	st, callErr := e.syms.GetNumAccelerators.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Out(&pin, &count),
	)
	if err := statusErr("LiteRtGetNumAccelerators", st, callErr); err != nil {
		return nil, err
	}
	if count == 0 {
		return nil, nil
	}

	out := make([]AcceleratorInfo, 0, int(count))
	for i := range count {
		idx := i
		var accHandle uintptr
		st, callErr = e.syms.GetAccelerator.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &idx),
			capi.Out(&pin, &accHandle),
		)
		if err := statusErr("LiteRtGetAccelerator", st, callErr); err != nil {
			return nil, err
		}

		var hw int32
		st, callErr = e.syms.GetAcceleratorHardwareSupport.CallStatus(
			&pin,
			capi.Ptr(&pin, &accHandle),
			capi.Out(&pin, &hw),
		)
		if err := statusErr("LiteRtGetAcceleratorHardwareSupport", st, callErr); err != nil {
			return nil, err
		}

		info := AcceleratorInfo{
			Index:           int(i),
			HardwareSupport: Accelerator(hw),
		}

		if e.syms.GetAcceleratorName != nil {
			var namePtr unsafe.Pointer
			nSt, nErr := e.syms.GetAcceleratorName.CallStatus(
				&pin,
				capi.Ptr(&pin, &accHandle),
				capi.Out(&pin, &namePtr),
			)
			if nErr == nil && nSt == 0 && namePtr != nil {
				info.Name = capi.GoString(namePtr)
			}
		}

		if e.syms.GetAcceleratorVersion != nil {
			var rawVer [capi.APIVersionSize]byte
			pin.Pin(&rawVer[0])
			verPtr := unsafe.Pointer(&rawVer[0])
			vSt, vErr := e.syms.GetAcceleratorVersion.CallStatus(
				&pin,
				capi.Ptr(&pin, &accHandle),
				capi.Ptr(&pin, &verPtr),
			)
			if vErr == nil && vSt == 0 {
				if maj, minV, pat, dErr := capi.DecodeAPIVersion(rawVer[:]); dErr == nil {
					info.Version = fmt.Sprintf("%d.%d.%d", maj, minV, pat)
				}
			}
		}

		out = append(out, info)
	}
	return out, nil
}

// Close destroys the native environment and releases retained option buffers.
// Close is safe to call multiple times.
func (e *Environment) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if e.closed.Swap(true) {
		e.mu.Unlock()
		return nil
	}
	h := e.handle
	syms := e.syms
	e.mu.Unlock()

	untrackHandle(e)

	var err error
	if h != 0 && syms != nil {
		var pin runtime.Pinner
		hh := h
		err = statusErr("LiteRtDestroyEnvironment", 0, syms.DestroyEnvironment.CallVoid(capi.Ptr(&pin, &hh)))
		pin.Unpin()
	}

	e.mu.Lock()
	e.pin.Unpin()
	e.retained = nil
	e.mu.Unlock()
	return err
}
