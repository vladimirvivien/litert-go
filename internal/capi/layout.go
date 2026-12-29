package capi

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"
)

// ABI constants matching LiteRT 2.5.0+ headers across Linux, macOS, and Windows.
const (
	// MaxRank is LITERT_TENSOR_MAX_RANK.
	MaxRank = 8
	// LayoutSize is sizeof(LiteRtLayout) in bytes.
	LayoutSize = 68
	// RankedTensorTypeSize is sizeof(LiteRtRankedTensorType) in bytes.
	RankedTensorTypeSize = 72
	// EnvOptionSize is sizeof(LiteRtEnvOption) in bytes.
	EnvOptionSize = 24
	// QuantizationPerTensorSize is sizeof(LiteRtQuantizationPerTensor) in bytes.
	QuantizationPerTensorSize = 16
	// QuantizationPerChannelSize is sizeof(LiteRtQuantizationPerChannel) in bytes.
	QuantizationPerChannelSize = 32
	// QuantizationBlockWiseSize is sizeof(LiteRtQuantizationBlockWise) in bytes.
	QuantizationBlockWiseSize = 24
	// APIVersionSize is sizeof(LiteRtApiVersion) in bytes.
	APIVersionSize = 12
	// AnySize is sizeof(LiteRtAny) in bytes on 64-bit targets.
	AnySize = 16
	// MetricSize is sizeof(LiteRtMetric) in bytes on 64-bit targets.
	MetricSize = 24
	// MemoryUsageSize is sizeof(LiteRtMemoryUsage) in bytes on 64-bit targets.
	MemoryUsageSize = 24
	// ProfiledEventDataSize is sizeof(ProfiledEventData) in bytes on 64-bit targets.
	ProfiledEventDataSize = 104
	// CustomOpKernelSize is sizeof(LiteRtCustomOpKernel) in bytes on 64-bit targets.
	CustomOpKernelSize = 32
)

// LiteRtAnyType discriminators from litert_any.h.
const (
	AnyTypeNone    int32 = 0
	AnyTypeBool    int32 = 1
	AnyTypeInt     int32 = 2
	AnyTypeReal    int32 = 3
	AnyTypeString  int32 = 8
	AnyTypeVoidPtr int32 = 9
)

// Layout mirrors LiteRtLayout (68 bytes).
type Layout struct {
	Rank       int
	HasStrides bool
	Dimensions []int32
	Strides    []uint32
}

// DecodeLayout decodes a 68-byte LiteRtLayout buffer.
func DecodeLayout(raw []byte) (Layout, error) {
	if len(raw) < LayoutSize {
		return Layout{}, fmt.Errorf("capi: layout buffer too short (%d < %d)", len(raw), LayoutSize)
	}
	header := binary.LittleEndian.Uint32(raw[0:4])
	rank := int(header & 0x7f)
	if rank > MaxRank {
		return Layout{}, fmt.Errorf("capi: tensor rank %d exceeds max %d", rank, MaxRank)
	}
	hasStrides := (header & 0x80) != 0

	dims := make([]int32, rank)
	for i := range rank {
		off := 4 + 4*i
		dims[i] = int32(binary.LittleEndian.Uint32(raw[off : off+4]))
	}
	var strides []uint32
	if hasStrides {
		strides = make([]uint32, rank)
		for i := range rank {
			off := 36 + 4*i
			strides[i] = binary.LittleEndian.Uint32(raw[off : off+4])
		}
	}
	return Layout{
		Rank:       rank,
		HasStrides: hasStrides,
		Dimensions: dims,
		Strides:    strides,
	}, nil
}

// EncodeLayout encodes a Layout into a 68-byte LiteRtLayout buffer.
func EncodeLayout(l Layout) ([]byte, error) {
	if l.Rank != 0 && l.Rank != len(l.Dimensions) {
		return nil, fmt.Errorf("capi: layout rank %d does not match dimensions length %d", l.Rank, len(l.Dimensions))
	}
	if len(l.Dimensions) > MaxRank {
		return nil, fmt.Errorf("capi: tensor rank %d exceeds max %d", len(l.Dimensions), MaxRank)
	}
	if l.HasStrides && len(l.Strides) != len(l.Dimensions) {
		return nil, fmt.Errorf("capi: strides length %d does not match rank %d", len(l.Strides), len(l.Dimensions))
	}
	raw := make([]byte, LayoutSize)
	header := uint32(len(l.Dimensions))
	if l.HasStrides {
		header |= 0x80
	}
	binary.LittleEndian.PutUint32(raw[0:4], header)
	for i, d := range l.Dimensions {
		binary.LittleEndian.PutUint32(raw[4+4*i:8+4*i], uint32(d))
	}
	if l.HasStrides {
		for i, s := range l.Strides {
			binary.LittleEndian.PutUint32(raw[36+4*i:40+4*i], s)
		}
	}
	return raw, nil
}

// DecodeRankedTensorType decodes a 72-byte LiteRtRankedTensorType buffer.
func DecodeRankedTensorType(raw []byte) (elementType int32, layout Layout, err error) {
	if len(raw) < RankedTensorTypeSize {
		return 0, Layout{}, fmt.Errorf("capi: ranked tensor type buffer too short (%d < %d)", len(raw), RankedTensorTypeSize)
	}
	elementType = int32(binary.LittleEndian.Uint32(raw[0:4]))
	layout, err = DecodeLayout(raw[4:RankedTensorTypeSize])
	if err != nil {
		return 0, Layout{}, err
	}
	return elementType, layout, nil
}

// EncodeRankedTensorType encodes an element type and dimensions into a 72-byte
// LiteRtRankedTensorType buffer.
func EncodeRankedTensorType(elementType int32, dims []int32) ([]byte, error) {
	return EncodeRankedTensorTypeLayout(elementType, Layout{
		Rank:       len(dims),
		Dimensions: dims,
	})
}

// EncodeRankedTensorTypeLayout encodes an element type and full Layout (including
// optional explicit strides) into a 72-byte LiteRtRankedTensorType buffer.
func EncodeRankedTensorTypeLayout(elementType int32, l Layout) ([]byte, error) {
	layoutRaw, err := EncodeLayout(l)
	if err != nil {
		return nil, err
	}
	raw := make([]byte, RankedTensorTypeSize)
	binary.LittleEndian.PutUint32(raw[0:4], uint32(elementType))
	copy(raw[4:RankedTensorTypeSize], layoutRaw)
	return raw, nil
}

// EnvOptionValue carries a single serialized LiteRtEnvOption entry. String
// pointers must already point to pinned NUL-terminated bytes retained by the caller.
// When AnyType is AnyTypeVoidPtr and PtrVal is nil, PtrAddr is serialized instead.
type EnvOptionValue struct {
	Tag     int32
	AnyType int32
	IntVal  int64
	PtrVal  unsafe.Pointer
	PtrAddr uintptr
}

// EncodeEnvOptions writes options into a contiguous C LiteRtEnvOption array.
func EncodeEnvOptions(opts []EnvOptionValue) ([]byte, error) {
	if len(opts) == 0 {
		return nil, nil
	}
	buf := make([]byte, len(opts)*EnvOptionSize)
	for i, o := range opts {
		base := i * EnvOptionSize
		binary.LittleEndian.PutUint32(buf[base:base+4], uint32(o.Tag))
		binary.LittleEndian.PutUint32(buf[base+8:base+12], uint32(o.AnyType))
		switch o.AnyType {
		case AnyTypeInt, AnyTypeBool:
			binary.LittleEndian.PutUint64(buf[base+16:base+24], uint64(o.IntVal))
		case AnyTypeString:
			binary.LittleEndian.PutUint64(buf[base+16:base+24], uint64(uintptr(o.PtrVal)))
		case AnyTypeVoidPtr:
			addr := o.PtrAddr
			if o.PtrVal != nil {
				addr = uintptr(o.PtrVal)
			}
			binary.LittleEndian.PutUint64(buf[base+16:base+24], uint64(addr))
		default:
			return nil, fmt.Errorf("capi: unsupported env option AnyType %d", o.AnyType)
		}
	}
	return buf, nil
}

// DecodePerTensorQuantization decodes LiteRtQuantizationPerTensor (16 bytes).
func DecodePerTensorQuantization(raw []byte) (scale float32, zeroPoint int64, err error) {
	if len(raw) < QuantizationPerTensorSize {
		return 0, 0, fmt.Errorf("capi: per-tensor quantization buffer too short (%d < %d)", len(raw), QuantizationPerTensorSize)
	}
	scale = math.Float32frombits(binary.LittleEndian.Uint32(raw[0:4]))
	zeroPoint = int64(binary.LittleEndian.Uint64(raw[8:16]))
	return scale, zeroPoint, nil
}

// RawPerChannelQuantization matches the C ABI layout of
// LiteRtQuantizationPerChannel (32 bytes on 64-bit targets).
type RawPerChannelQuantization struct {
	QuantizedDimension int32
	_                  int32
	NumChannels        uint64
	Scales             unsafe.Pointer
	ZeroPoints         unsafe.Pointer
}

// CopyPerChannelQuantization copies C-owned per-channel quantization arrays
// into Go-owned slices.
func CopyPerChannelQuantization(raw RawPerChannelQuantization) (dim int32, scales []float32, zeroPoints []int64) {
	if raw.NumChannels == 0 || raw.NumChannels > uint64(math.MaxInt)/8 {
		return raw.QuantizedDimension, nil, nil
	}
	n := int(raw.NumChannels)
	if raw.Scales != nil {
		scales = make([]float32, n)
		copy(scales, unsafe.Slice((*float32)(raw.Scales), n))
	}
	if raw.ZeroPoints != nil {
		zeroPoints = make([]int64, n)
		copy(zeroPoints, unsafe.Slice((*int64)(raw.ZeroPoints), n))
	}
	return raw.QuantizedDimension, scales, zeroPoints
}

// RawBlockWiseQuantization matches the C ABI layout of
// LiteRtQuantizationBlockWise (24 bytes on 64-bit targets).
type RawBlockWiseQuantization struct {
	Scales     uintptr
	ZeroPoints uintptr
	BlockSize  int32
	_          int32
}

// DecodeAPIVersion decodes LiteRtApiVersion (three little-endian int32 fields:
// major, minor, patch).
func DecodeAPIVersion(raw []byte) (major, minor, patch int32, err error) {
	if len(raw) < APIVersionSize {
		return 0, 0, 0, fmt.Errorf("capi: API version buffer too short (%d < %d)", len(raw), APIVersionSize)
	}
	major = int32(binary.LittleEndian.Uint32(raw[0:4]))
	minor = int32(binary.LittleEndian.Uint32(raw[4:8]))
	patch = int32(binary.LittleEndian.Uint32(raw[8:12]))
	return major, minor, patch, nil
}

// RawMetric matches the 64-bit C ABI layout of LiteRtMetric (24 bytes).
type RawMetric struct {
	Name  unsafe.Pointer
	Type  int32
	_     int32
	Value uint64
}

// RawMemoryUsage matches LiteRtMemoryUsage (24 bytes on 64-bit targets).
type RawMemoryUsage struct {
	TotalAllocatedBytes   uint64
	InUseAllocatedBytes   uint64
	PrivateFootprintBytes uint64
}

// RawProfiledEventData matches ProfiledEventData (104 bytes on 64-bit targets).
type RawProfiledEventData struct {
	Tag              unsafe.Pointer
	EventType        int32
	_                int32
	StartTimestampUS uint64
	ElapsedTimeUS    uint64
	BeginMemUsage    RawMemoryUsage
	EndMemUsage      RawMemoryUsage
	Metadata1        uint64
	Metadata2        uint64
	Source           int32
	_                int32
}

// RawCustomOpKernel matches LiteRtCustomOpKernel (32 bytes on 64-bit targets).
type RawCustomOpKernel struct {
	Init             uintptr
	GetOutputLayouts uintptr
	Run              uintptr
	Destroy          uintptr
}

// GoStringFromAddr copies a NUL-terminated C string at addr into a Go string,
// returning "" when addr is zero.
func GoStringFromAddr(addr uintptr) string {
	if addr == 0 {
		return ""
	}
	return GoString(cAddrToPointer(addr))
}

// DecodeMetricValue copies a RawMetric's name and typed value into Go values
// while the owning LiteRtMetrics handle is still alive.
func DecodeMetricValue(raw RawMetric) (name string, anyType int32, boolVal bool, intVal int64, realVal float64, strVal string, ptrVal uintptr) {
	if raw.Name != nil {
		name = GoString(raw.Name)
	}
	anyType = raw.Type
	switch raw.Type {
	case AnyTypeBool:
		boolVal = (raw.Value & 0xff) != 0
	case AnyTypeInt:
		intVal = int64(raw.Value)
	case AnyTypeReal:
		realVal = math.Float64frombits(raw.Value)
	case AnyTypeString:
		strVal = GoStringFromAddr(uintptr(raw.Value))
	case AnyTypeVoidPtr:
		ptrVal = uintptr(raw.Value)
	}
	return name, anyType, boolVal, intVal, realVal, strVal, ptrVal
}
