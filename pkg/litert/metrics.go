package litert

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/vladimirvivien/litert-go/internal/capi"
)

// MetricType identifies the value representation stored in a Metric.
type MetricType int32

const (
	MetricNone   MetricType = MetricType(capi.AnyTypeNone)
	MetricBool   MetricType = MetricType(capi.AnyTypeBool)
	MetricInt    MetricType = MetricType(capi.AnyTypeInt)
	MetricFloat  MetricType = MetricType(capi.AnyTypeReal)
	MetricString MetricType = MetricType(capi.AnyTypeString)
	MetricPtr    MetricType = MetricType(capi.AnyTypeVoidPtr)
)

// String returns a human-readable name for the metric value type.
func (t MetricType) String() string {
	switch t {
	case MetricNone:
		return "none"
	case MetricBool:
		return "bool"
	case MetricInt:
		return "int"
	case MetricFloat:
		return "float"
	case MetricString:
		return "string"
	case MetricPtr:
		return "ptr"
	default:
		return fmt.Sprintf("MetricType(%d)", int32(t))
	}
}

// Metric holds a single hardware-specific metric copied out of LiteRtMetrics.
type Metric struct {
	Name        string
	Type        MetricType
	BoolValue   bool
	IntValue    int64
	FloatValue  float64
	StringValue string
	PtrValue    uintptr
}

// String formats m as "name=value".
func (m Metric) String() string {
	switch m.Type {
	case MetricBool:
		return fmt.Sprintf("%s=%t", m.Name, m.BoolValue)
	case MetricInt:
		return fmt.Sprintf("%s=%d", m.Name, m.IntValue)
	case MetricFloat:
		return fmt.Sprintf("%s=%g", m.Name, m.FloatValue)
	case MetricString:
		return fmt.Sprintf("%s=%q", m.Name, m.StringValue)
	case MetricPtr:
		return fmt.Sprintf("%s=%#x", m.Name, m.PtrValue)
	default:
		return m.Name
	}
}

// StartMetricsCollection starts collecting hardware-specific metrics across
// active delegates at the requested detail level (>= 0).
func (c *CompiledModel) StartMetricsCollection(detailLevel int) error {
	if !c.valid() {
		return ErrClosed
	}
	if detailLevel < 0 {
		return &Error{
			Op:       "CompiledModel.StartMetricsCollection",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("detail level must be >= 0, got %d", detailLevel),
		}
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	h := c.handle
	dl := int32(detailLevel)
	st, callErr := c.syms.CompiledModelStartMetricsCollection.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &dl),
	)
	return statusErr("LiteRtCompiledModelStartMetricsCollection", st, callErr)
}

// StopMetricsCollection stops hardware metrics collection, copies all reported
// metrics into Go-owned values, and destroys the temporary native metrics
// container before returning.
func (c *CompiledModel) StopMetricsCollection() ([]Metric, error) {
	if !c.valid() {
		return nil, ErrClosed
	}
	var pin runtime.Pinner
	defer pin.Unpin()

	var mh uintptr
	st, callErr := c.syms.CreateMetrics.CallStatus(&pin, capi.Out(&pin, &mh))
	if err := statusErr("LiteRtCreateMetrics", st, callErr); err != nil {
		return nil, err
	}
	defer func() {
		if mh != 0 {
			var destroyPin runtime.Pinner
			dmh := mh
			_ = c.syms.DestroyMetrics.CallVoid(capi.Ptr(&destroyPin, &dmh))
			destroyPin.Unpin()
		}
	}()

	ch := c.handle
	cmh := mh
	st, callErr = c.syms.CompiledModelStopMetricsCollection.CallStatus(
		&pin,
		capi.Ptr(&pin, &ch),
		capi.Ptr(&pin, &cmh),
	)
	if err := statusErr("LiteRtCompiledModelStopMetricsCollection", st, callErr); err != nil {
		return nil, err
	}
	return readMetricsHandle(c.syms, mh)
}

func readMetricsHandle(syms *capi.Symbols, mh uintptr) ([]Metric, error) {
	var pin runtime.Pinner
	defer pin.Unpin()

	h := mh
	var count int32
	st, callErr := syms.GetNumMetrics.CallStatus(&pin, capi.Ptr(&pin, &h), capi.Out(&pin, &count))
	if err := statusErr("LiteRtGetNumMetrics", st, callErr); err != nil {
		return nil, err
	}
	if count <= 0 {
		return nil, nil
	}

	out := make([]Metric, int(count))
	for i := range int(count) {
		idx := int32(i)
		var raw capi.RawMetric
		st, callErr = syms.GetMetric.CallStatus(
			&pin,
			capi.Ptr(&pin, &h),
			capi.Ptr(&pin, &idx),
			capi.Out(&pin, &raw),
		)
		if err := statusErr("LiteRtGetMetric", st, callErr); err != nil {
			return nil, err
		}
		name, anyType, bVal, iVal, rVal, sVal, pVal := capi.DecodeMetricValue(raw)
		out[i] = Metric{
			Name:        name,
			Type:        MetricType(anyType),
			BoolValue:   bVal,
			IntValue:    iVal,
			FloatValue:  rVal,
			StringValue: sVal,
			PtrValue:    pVal,
		}
	}
	return out, nil
}

func appendMetricHandle(syms *capi.Symbols, mh uintptr, m Metric) error {
	nameBytes := capi.CBytes(m.Name)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&nameBytes[0])

	raw := capi.RawMetric{
		Name: unsafe.Pointer(&nameBytes[0]),
		Type: int32(m.Type),
	}
	switch m.Type {
	case MetricBool:
		if m.BoolValue {
			raw.Value = 1
		}
	case MetricInt:
		raw.Value = uint64(m.IntValue)
	case MetricFloat:
		raw.Value = math.Float64bits(m.FloatValue)
	case MetricString:
		valBytes := capi.CBytes(m.StringValue)
		pin.Pin(&valBytes[0])
		raw.Value = uint64(uintptr(unsafe.Pointer(&valBytes[0])))
	case MetricPtr:
		raw.Value = uint64(m.PtrValue)
	}

	h := mh
	rawPtr := unsafe.Pointer(&raw)
	pin.Pin(&raw)
	st, callErr := syms.AppendMetric.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &rawPtr),
	)
	return statusErr("LiteRtAppendMetric", st, callErr)
}

// SetDispatchAnnotation sets an NPU/delegate dispatch annotation key-value pair
// on the specified model signature index.
func (c *CompiledModel) SetDispatchAnnotation(sig int, key, value string) error {
	if !c.valid() {
		return ErrClosed
	}
	if sig < 0 {
		return &Error{Op: "CompiledModel.SetDispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid signature index %d", sig)}
	}
	if key == "" {
		return &Error{Op: "CompiledModel.SetDispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: "annotation key cannot be empty"}
	}
	keyBytes := capi.CBytes(key)
	valBytes := capi.CBytes(value)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&keyBytes[0])
	pin.Pin(&valBytes[0])

	h := c.handle
	s := uint64(sig)
	kPtr := unsafe.Pointer(&keyBytes[0])
	vPtr := unsafe.Pointer(&valBytes[0])
	st, callErr := c.syms.CompiledModelSetDispatchAnnotation.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
		capi.Ptr(&pin, &kPtr),
		capi.Ptr(&pin, &vPtr),
	)
	return statusErr("LiteRtCompiledModelSetDispatchAnnotation", st, callErr)
}

// DispatchAnnotation looks up an NPU/delegate dispatch annotation for the
// specified signature index, returning ("", false, nil) when unset.
func (c *CompiledModel) DispatchAnnotation(sig int, key string) (string, bool, error) {
	if !c.valid() {
		return "", false, ErrClosed
	}
	if sig < 0 {
		return "", false, &Error{Op: "CompiledModel.DispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid signature index %d", sig)}
	}
	if key == "" {
		return "", false, &Error{Op: "CompiledModel.DispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: "annotation key cannot be empty"}
	}
	keyBytes := capi.CBytes(key)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&keyBytes[0])

	h := c.handle
	s := uint64(sig)
	kPtr := unsafe.Pointer(&keyBytes[0])
	var out unsafe.Pointer
	st, callErr := c.syms.CompiledModelGetDispatchAnnotation.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
		capi.Ptr(&pin, &kPtr),
		capi.Out(&pin, &out),
	)
	if err := statusErr("LiteRtCompiledModelGetDispatchAnnotation", st, callErr); err != nil {
		return "", false, err
	}
	if out == nil {
		return "", false, nil
	}
	return capi.GoString(out), true, nil
}

// RemoveDispatchAnnotation removes an NPU/delegate dispatch annotation from the
// specified signature index.
func (c *CompiledModel) RemoveDispatchAnnotation(sig int, key string) error {
	if !c.valid() {
		return ErrClosed
	}
	if sig < 0 {
		return &Error{Op: "CompiledModel.RemoveDispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid signature index %d", sig)}
	}
	if key == "" {
		return &Error{Op: "CompiledModel.RemoveDispatchAnnotation", Sentinel: ErrInvalidArgument, Msg: "annotation key cannot be empty"}
	}
	keyBytes := capi.CBytes(key)
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&keyBytes[0])

	h := c.handle
	s := uint64(sig)
	kPtr := unsafe.Pointer(&keyBytes[0])
	st, callErr := c.syms.CompiledModelRemoveDispatchAnnotation.CallStatus(
		&pin,
		capi.Ptr(&pin, &h),
		capi.Ptr(&pin, &s),
		capi.Ptr(&pin, &kPtr),
	)
	return statusErr("LiteRtCompiledModelRemoveDispatchAnnotation", st, callErr)
}
