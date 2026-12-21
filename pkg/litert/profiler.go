package litert

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// ProfilerEventType mirrors LiteRtProfilerEventType bit flags.
type ProfilerEventType int32

const (
	ProfilerEventDefault                        ProfilerEventType = 1
	ProfilerEventOperatorInvoke                 ProfilerEventType = 1 << 1
	ProfilerEventDelegateOperatorInvoke         ProfilerEventType = 1 << 2
	ProfilerEventDelegateProfiledOperatorInvoke ProfilerEventType = 1 << 3
	ProfilerEventGeneralRuntimeInstrumentation  ProfilerEventType = 1 << 4
	ProfilerEventTelemetry                      ProfilerEventType = 1 << 5
	ProfilerEventTelemetryReportSettings        ProfilerEventType = 1 << 6
	ProfilerEventTelemetryDelegate              ProfilerEventType = 1 << 7
	ProfilerEventTelemetryDelegateSettings      ProfilerEventType = 1 << 8
)

// String returns a concise name for the profiler event type.
func (t ProfilerEventType) String() string {
	switch t {
	case ProfilerEventDefault:
		return "default"
	case ProfilerEventOperatorInvoke:
		return "operator_invoke"
	case ProfilerEventDelegateOperatorInvoke:
		return "delegate_operator_invoke"
	case ProfilerEventDelegateProfiledOperatorInvoke:
		return "delegate_profiled_operator_invoke"
	case ProfilerEventGeneralRuntimeInstrumentation:
		return "general_runtime_instrumentation"
	case ProfilerEventTelemetry:
		return "telemetry"
	case ProfilerEventTelemetryReportSettings:
		return "telemetry_report_settings"
	case ProfilerEventTelemetryDelegate:
		return "telemetry_delegate"
	case ProfilerEventTelemetryDelegateSettings:
		return "telemetry_delegate_settings"
	default:
		return fmt.Sprintf("ProfilerEventType(%d)", int32(t))
	}
}

// ProfiledEventSource identifies the LiteRT layer that recorded an event.
type ProfiledEventSource int32

const (
	ProfiledEventSourceLiteRT            ProfiledEventSource = 0
	ProfiledEventSourceTFLiteInterpreter ProfiledEventSource = 1
	ProfiledEventSourceTFLiteDelegate    ProfiledEventSource = 2
)

// String returns a concise name for the profiled event source.
func (s ProfiledEventSource) String() string {
	switch s {
	case ProfiledEventSourceLiteRT:
		return "litert"
	case ProfiledEventSourceTFLiteInterpreter:
		return "tflite_interpreter"
	case ProfiledEventSourceTFLiteDelegate:
		return "tflite_delegate"
	default:
		return fmt.Sprintf("ProfiledEventSource(%d)", int32(s))
	}
}

// MemoryUsage holds memory snapshot counters captured around a profiled event.
type MemoryUsage struct {
	TotalAllocatedBytes   uint64
	InUseAllocatedBytes   uint64
	PrivateFootprintBytes uint64
}

// ProfiledEvent holds a single decoded LiteRT profiler event copied into Go memory.
type ProfiledEvent struct {
	Tag              string
	Type             ProfilerEventType
	StartTimestampUS uint64
	ElapsedTimeUS    uint64
	BeginMemUsage    MemoryUsage
	EndMemUsage      MemoryUsage
	Metadata1        uint64
	Metadata2        uint64
	Source           ProfiledEventSource
}

// Profiler returns the profiler handle owned by CompiledModel.
func (c *CompiledModel) Profiler() (*Profiler, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	var ph uintptr
	st, callErr := c.syms.CompiledModelGetProfiler.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &ph))
	if err := statusErr("LiteRtCompiledModelGetProfiler", st, callErr); err != nil {
		return nil, err
	}
	return &Profiler{syms: c.syms, handle: ph, cm: c}, nil
}

// NewProfiler allocates a standalone caller-owned LiteRtProfiler capable of
// storing up to size events. Call Close when finished.
func NewProfiler(size int) (*Profiler, error) {
	if size <= 0 {
		return nil, &Error{
			Op:       "NewProfiler",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("profiler size must be positive, got %d", size),
		}
	}
	syms, err := ensureInit("")
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	sz := int32(size)
	var ph uintptr
	st, callErr := syms.CreateProfiler.CallStatus(&pin, capi.Ptr(&pin, &sz), capi.Out(&pin, &ph))
	if err := statusErr("LiteRtCreateProfiler", st, callErr); err != nil {
		return nil, err
	}
	p := &Profiler{syms: syms, handle: ph, owned: true}
	trackHandle(p)
	return p, nil
}

// Profiler wraps a LiteRtProfiler handle, either owned by a CompiledModel or
// standalone and caller-owned (created via NewProfiler).
type Profiler struct {
	syms   *capi.Symbols
	handle uintptr
	cm     *CompiledModel
	owned  bool
	closed atomic.Bool
}

func (p *Profiler) valid() bool {
	if p == nil || p.handle == 0 || p.syms == nil || p.closed.Load() {
		return false
	}
	if !p.owned && !p.cm.valid() {
		return false
	}
	return true
}

// Close destroys a standalone caller-owned Profiler. It is a safe no-op for
// nil or CompiledModel-owned profilers.
func (p *Profiler) Close() error {
	if p == nil || !p.owned {
		return nil
	}
	if p.closed.Swap(true) {
		return nil
	}
	untrackHandle(p)
	var pin runtime.Pinner
	h := p.handle
	err := statusErr("LiteRtDestroyProfiler", 0, p.syms.DestroyProfiler.CallVoid(capi.Ptr(&pin, &h)))
	pin.Unpin()
	return err
}

// Start begins recording profiler events.
func (p *Profiler) Start() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.StartProfiler, "LiteRtStartProfiler")
}

// Stop stops recording profiler events.
func (p *Profiler) Stop() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.StopProfiler, "LiteRtStopProfiler")
}

// Reset clears recorded profiler events.
func (p *Profiler) Reset() error {
	if !p.valid() {
		return ErrClosed
	}
	return p.callSimple(p.syms.ResetProfiler, "LiteRtResetProfiler")
}

func (p *Profiler) callSimple(fn *capi.LazyFun, op string) error {
	var pin runtime.Pinner
	defer pin.Unpin()
	h := p.handle
	st, callErr := fn.CallStatus(&pin, capi.Ptr(&pin, &h))
	return statusErr(op, st, callErr)
}

// SetEventSource sets the source classification applied to subsequently
// recorded events.
func (p *Profiler) SetEventSource(src ProfiledEventSource) error {
	if !p.valid() {
		return ErrClosed
	}
	if src < ProfiledEventSourceLiteRT || src > ProfiledEventSourceTFLiteDelegate {
		return &Error{
			Op:       "Profiler.SetEventSource",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("invalid profiled event source %d", src),
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := p.handle
	s := int32(src)
	st, callErr := p.syms.SetProfilerCurrentEventSource.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
	)
	return statusErr("LiteRtSetProfilerCurrentEventSource", st, callErr)
}

// NumEvents returns the number of captured profiling events.
func (p *Profiler) NumEvents() (int, error) {
	if !p.valid() {
		return 0, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := p.handle
	var n int32
	st, callErr := p.syms.GetNumProfilerEvents.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &n))
	if err := statusErr("LiteRtGetNumProfilerEvents", st, callErr); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Events copies all captured profiler events into Go-owned structs. Returns
// (nil, nil) when no events have been recorded yet.
func (p *Profiler) Events() ([]ProfiledEvent, error) {
	n, err := p.NumEvents()
	if err != nil {
		return nil, err
	}
	if n <= 0 {
		return nil, nil
	}

	raw := make([]capi.RawProfiledEventData, n)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&raw[0])

	h := p.handle
	count := int32(n)
	rawPtr := unsafe.Pointer(&raw[0])
	st, callErr := p.syms.GetProfilerEvents.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &count),
		capi.Ptr(&pin, &rawPtr),
	)
	if err := statusErr("LiteRtGetProfilerEvents", st, callErr); err != nil {
		return nil, err
	}

	out := make([]ProfiledEvent, n)
	for i, item := range raw {
		tag := ""
		if item.Tag != nil {
			tag = capi.GoString(item.Tag)
		}
		out[i] = ProfiledEvent{
			Tag:              tag,
			Type:             ProfilerEventType(item.EventType),
			StartTimestampUS: item.StartTimestampUS,
			ElapsedTimeUS:    item.ElapsedTimeUS,
			BeginMemUsage: MemoryUsage{
				TotalAllocatedBytes:   item.BeginMemUsage.TotalAllocatedBytes,
				InUseAllocatedBytes:   item.BeginMemUsage.InUseAllocatedBytes,
				PrivateFootprintBytes: item.BeginMemUsage.PrivateFootprintBytes,
			},
			EndMemUsage: MemoryUsage{
				TotalAllocatedBytes:   item.EndMemUsage.TotalAllocatedBytes,
				InUseAllocatedBytes:   item.EndMemUsage.InUseAllocatedBytes,
				PrivateFootprintBytes: item.EndMemUsage.PrivateFootprintBytes,
			},
			Metadata1: item.Metadata1,
			Metadata2: item.Metadata2,
			Source:    ProfiledEventSource(item.Source),
		}
	}
	return out, nil
}

// Summary formats and returns the profiler summary string for the owning
// CompiledModel. For standalone profilers created with NewProfiler, use
// SummaryFor.
func (p *Profiler) Summary() (string, error) {
	if !p.valid() {
		return "", ErrClosed
	}
	if p.cm == nil {
		return "", &Error{
			Op:       "Profiler.Summary",
			Sentinel: ErrInvalidArgument,
			Msg:      "standalone profiler requires SummaryFor(compiledModel)",
		}
	}
	return p.SummaryFor(p.cm)
}

// SummaryFor formats and returns the profiler summary string against cm.
func (p *Profiler) SummaryFor(cm *CompiledModel) (string, error) {
	if !p.valid() || !cm.valid() {
		return "", ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	ph := p.handle
	cmh := cm.handle
	var out unsafe.Pointer
	st, callErr := p.syms.GetProfileSummary.CallStatus(
		&pin,
		capi.Ptr(&pin, &ph),
		capi.Ptr(&pin, &cmh),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtGetProfileSummary", st, callErr); err != nil {
		return "", err
	}
	if out == nil {
		return "", nil
	}
	s := capi.GoString(out)
	capi.Free(out)
	return s, nil
}
