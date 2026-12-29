package capi

import (
	"encoding/binary"
	"math"
	"runtime"
	"testing"
	"unsafe"
)

func TestLayoutCodec(t *testing.T) {
	raw, err := EncodeRankedTensorType(1, []int32{1, 224, 224, 3})
	if err != nil {
		t.Fatalf("EncodeRankedTensorType: %v", err)
	}
	if len(raw) != RankedTensorTypeSize {
		t.Fatalf("len(raw) = %d, want %d", len(raw), RankedTensorTypeSize)
	}
	// Verify fixed LiteRT 2.5.0+ offsets: elem@0, header@4, dims@8.
	if got := int32(binary.LittleEndian.Uint32(raw[0:4])); got != 1 {
		t.Fatalf("element_type = %d, want 1", got)
	}
	if got := int32(binary.LittleEndian.Uint32(raw[8:12])); got != 1 {
		t.Fatalf("dim[0] at offset 8 = %d, want 1", got)
	}
	if got := int32(binary.LittleEndian.Uint32(raw[12:16])); got != 224 {
		t.Fatalf("dim[1] at offset 12 = %d, want 224", got)
	}

	elem, layout, err := DecodeRankedTensorType(raw)
	if err != nil {
		t.Fatalf("DecodeRankedTensorType: %v", err)
	}
	if elem != 1 || layout.Rank != 4 || layout.HasStrides {
		t.Fatalf("unexpected decoded metadata: elem=%d layout=%+v", elem, layout)
	}
	wantDims := []int32{1, 224, 224, 3}
	for i, w := range wantDims {
		if layout.Dimensions[i] != w {
			t.Fatalf("dim[%d] = %d, want %d", i, layout.Dimensions[i], w)
		}
	}
}

func TestLayoutStridesAndDynamicDims(t *testing.T) {
	raw, err := EncodeLayout(Layout{
		HasStrides: true,
		Dimensions: []int32{-1, 16},
		Strides:    []uint32{16, 1},
	})
	if err != nil {
		t.Fatalf("EncodeLayout: %v", err)
	}
	if len(raw) != LayoutSize {
		t.Fatalf("len(raw) = %d, want %d", len(raw), LayoutSize)
	}
	got, err := DecodeLayout(raw)
	if err != nil {
		t.Fatalf("DecodeLayout: %v", err)
	}
	if got.Rank != 2 || !got.HasStrides || got.Dimensions[0] != -1 || got.Strides[0] != 16 {
		t.Fatalf("unexpected layout: %+v", got)
	}
}

func TestLayoutBoundsErrors(t *testing.T) {
	if _, err := DecodeLayout(make([]byte, LayoutSize-1)); err == nil {
		t.Fatal("expected error for short layout")
	}
	if _, _, err := DecodeRankedTensorType(make([]byte, RankedTensorTypeSize-1)); err == nil {
		t.Fatal("expected error for short ranked tensor type")
	}
	badRank := make([]byte, LayoutSize)
	binary.LittleEndian.PutUint32(badRank[0:4], 9)
	if _, err := DecodeLayout(badRank); err == nil {
		t.Fatal("expected error for rank > 8")
	}
	if _, err := EncodeRankedTensorType(1, make([]int32, MaxRank+1)); err == nil {
		t.Fatal("expected error encoding rank > 8")
	}
	if _, err := EncodeLayout(Layout{HasStrides: true, Dimensions: []int32{1, 2}, Strides: []uint32{1}}); err == nil {
		t.Fatal("expected error on mismatched strides length")
	}
}

func TestEncodeEnvOptions(t *testing.T) {
	cs := CBytes("/tmp/cache")
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&cs[0])

	buf, err := EncodeEnvOptions([]EnvOptionValue{
		{Tag: 18, AnyType: AnyTypeString, PtrVal: unsafe.Pointer(&cs[0])},
		{Tag: 25, AnyType: AnyTypeInt, IntVal: 3},
		{Tag: 8, AnyType: AnyTypeVoidPtr, PtrAddr: 0xDEADBEEF},
	})
	if err != nil {
		t.Fatalf("EncodeEnvOptions: %v", err)
	}
	if len(buf) != 3*EnvOptionSize {
		t.Fatalf("len = %d, want %d", len(buf), 3*EnvOptionSize)
	}
	if got := int32(binary.LittleEndian.Uint32(buf[48:52])); got != 8 {
		t.Fatalf("tag[2] = %d, want 8", got)
	}
	if got := int32(binary.LittleEndian.Uint32(buf[56:60])); got != AnyTypeVoidPtr {
		t.Fatalf("type[2] = %d, want %d", got, AnyTypeVoidPtr)
	}
	if got := binary.LittleEndian.Uint64(buf[64:72]); got != 0xDEADBEEF {
		t.Fatalf("ptrAddr[2] = %#x, want 0xDEADBEEF", got)
	}
	if got := int32(binary.LittleEndian.Uint32(buf[0:4])); got != 18 {
		t.Fatalf("tag[0] = %d, want 18", got)
	}
	if got := int32(binary.LittleEndian.Uint32(buf[8:12])); got != AnyTypeString {
		t.Fatalf("type[0] = %d, want %d", got, AnyTypeString)
	}
	if got := binary.LittleEndian.Uint64(buf[16:24]); got != uint64(uintptr(unsafe.Pointer(&cs[0]))) {
		t.Fatalf("ptr[0] = %#x, want %#x", got, uintptr(unsafe.Pointer(&cs[0])))
	}
	if got := int32(binary.LittleEndian.Uint32(buf[24:28])); got != 25 {
		t.Fatalf("tag[1] = %d, want 25", got)
	}
	if got := int64(binary.LittleEndian.Uint64(buf[40:48])); got != 3 {
		t.Fatalf("int[1] = %d, want 3", got)
	}
	if _, err := EncodeEnvOptions([]EnvOptionValue{{Tag: 1, AnyType: 99}}); err == nil {
		t.Fatal("expected error for unknown AnyType")
	}
}

func TestQuantizationDecoders(t *testing.T) {
	if got := unsafe.Sizeof(RawPerChannelQuantization{}); got != QuantizationPerChannelSize {
		t.Fatalf("sizeof(RawPerChannelQuantization) = %d, want %d", got, QuantizationPerChannelSize)
	}
	if got := unsafe.Sizeof(RawBlockWiseQuantization{}); got != QuantizationBlockWiseSize {
		t.Fatalf("sizeof(RawBlockWiseQuantization) = %d, want %d", got, QuantizationBlockWiseSize)
	}
	var bw RawBlockWiseQuantization
	if unsafe.Offsetof(bw.Scales) != 0 || unsafe.Offsetof(bw.ZeroPoints) != 8 || unsafe.Offsetof(bw.BlockSize) != 16 {
		t.Fatalf("unexpected RawBlockWiseQuantization field offsets: scales=%d zp=%d block=%d",
			unsafe.Offsetof(bw.Scales), unsafe.Offsetof(bw.ZeroPoints), unsafe.Offsetof(bw.BlockSize))
	}
	raw := make([]byte, QuantizationPerTensorSize)
	binary.LittleEndian.PutUint32(raw[0:4], math.Float32bits(0.125))
	binary.LittleEndian.PutUint64(raw[8:16], uint64(128))
	scale, zp, err := DecodePerTensorQuantization(raw)
	if err != nil {
		t.Fatalf("DecodePerTensorQuantization: %v", err)
	}
	if scale != 0.125 || zp != 128 {
		t.Fatalf("got scale=%v zp=%d, want 0.125 and 128", scale, zp)
	}

	scales := []float32{0.5, 0.25}
	zps := []int64{1, -2}
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&scales[0])
	pin.Pin(&zps[0])

	dim, outScales, outZPs := CopyPerChannelQuantization(RawPerChannelQuantization{
		QuantizedDimension: 3,
		NumChannels:        2,
		Scales:             unsafe.Pointer(&scales[0]),
		ZeroPoints:         unsafe.Pointer(&zps[0]),
	})
	if dim != 3 || len(outScales) != 2 || outScales[1] != 0.25 || outZPs[1] != -2 {
		t.Fatalf("unexpected per-channel copy: dim=%d scales=%v zps=%v", dim, outScales, outZPs)
	}
}

func TestMetricAndProfilerEventLayouts(t *testing.T) {
	if got := unsafe.Sizeof(RawMetric{}); got != MetricSize {
		t.Fatalf("sizeof(RawMetric) = %d, want %d", got, MetricSize)
	}
	var rm RawMetric
	if unsafe.Offsetof(rm.Name) != 0 || unsafe.Offsetof(rm.Type) != 8 || unsafe.Offsetof(rm.Value) != 16 {
		t.Fatalf("unexpected RawMetric offsets: name=%d type=%d value=%d",
			unsafe.Offsetof(rm.Name), unsafe.Offsetof(rm.Type), unsafe.Offsetof(rm.Value))
	}

	if got := unsafe.Sizeof(RawMemoryUsage{}); got != MemoryUsageSize {
		t.Fatalf("sizeof(RawMemoryUsage) = %d, want %d", got, MemoryUsageSize)
	}
	if got := unsafe.Sizeof(RawProfiledEventData{}); got != ProfiledEventDataSize {
		t.Fatalf("sizeof(RawProfiledEventData) = %d, want %d", got, ProfiledEventDataSize)
	}
	var pe RawProfiledEventData
	if unsafe.Offsetof(pe.Tag) != 0 ||
		unsafe.Offsetof(pe.EventType) != 8 ||
		unsafe.Offsetof(pe.StartTimestampUS) != 16 ||
		unsafe.Offsetof(pe.ElapsedTimeUS) != 24 ||
		unsafe.Offsetof(pe.BeginMemUsage) != 32 ||
		unsafe.Offsetof(pe.EndMemUsage) != 56 ||
		unsafe.Offsetof(pe.Metadata1) != 80 ||
		unsafe.Offsetof(pe.Metadata2) != 88 ||
		unsafe.Offsetof(pe.Source) != 96 {
		t.Fatalf("unexpected RawProfiledEventData offsets: tag=%d type=%d start=%d elapsed=%d begin=%d end=%d m1=%d m2=%d src=%d",
			unsafe.Offsetof(pe.Tag), unsafe.Offsetof(pe.EventType), unsafe.Offsetof(pe.StartTimestampUS),
			unsafe.Offsetof(pe.ElapsedTimeUS), unsafe.Offsetof(pe.BeginMemUsage), unsafe.Offsetof(pe.EndMemUsage),
			unsafe.Offsetof(pe.Metadata1), unsafe.Offsetof(pe.Metadata2), unsafe.Offsetof(pe.Source))
	}

	nameBytes := CBytes("metric_key")
	valBytes := CBytes("metric_val")
	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&nameBytes[0])
	pin.Pin(&valBytes[0])

	namePtr := unsafe.Pointer(&nameBytes[0])
	valAddr := uint64(uintptr(unsafe.Pointer(&valBytes[0])))

	n, typ, bVal, _, _, _, _ := DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeBool, Value: 1})
	if n != "metric_key" || typ != AnyTypeBool || !bVal {
		t.Fatalf("bool decode got name=%q typ=%d val=%v", n, typ, bVal)
	}
	negVal := int64(-42)
	_, typ, _, iVal, _, _, _ := DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeInt, Value: uint64(negVal)})
	if typ != AnyTypeInt || iVal != -42 {
		t.Fatalf("int decode got typ=%d val=%d", typ, iVal)
	}
	_, typ, _, _, rVal, _, _ := DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeReal, Value: math.Float64bits(3.5)})
	if typ != AnyTypeReal || rVal != 3.5 {
		t.Fatalf("real decode got typ=%d val=%v", typ, rVal)
	}
	_, typ, _, _, _, sVal, _ := DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeString, Value: valAddr})
	if typ != AnyTypeString || sVal != "metric_val" {
		t.Fatalf("string decode got typ=%d val=%q", typ, sVal)
	}
	_, typ, _, _, _, _, pVal := DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeVoidPtr, Value: 0x1234})
	if typ != AnyTypeVoidPtr || pVal != 0x1234 {
		t.Fatalf("ptr decode got typ=%d val=%#x", typ, pVal)
	}
	_, typ, bVal, iVal, rVal, sVal, pVal = DecodeMetricValue(RawMetric{Name: namePtr, Type: AnyTypeNone, Value: 99})
	if typ != AnyTypeNone || bVal || iVal != 0 || rVal != 0 || sVal != "" || pVal != 0 {
		t.Fatalf("none decode returned non-zero value")
	}
}

func TestCustomOpKernelLayout(t *testing.T) {
	if got := unsafe.Sizeof(RawCustomOpKernel{}); got != CustomOpKernelSize {
		t.Fatalf("sizeof(RawCustomOpKernel) = %d, want %d", got, CustomOpKernelSize)
	}
	var k RawCustomOpKernel
	if unsafe.Offsetof(k.Init) != 0 ||
		unsafe.Offsetof(k.GetOutputLayouts) != 8 ||
		unsafe.Offsetof(k.Run) != 16 ||
		unsafe.Offsetof(k.Destroy) != 24 {
		t.Fatalf("unexpected RawCustomOpKernel offsets: init=%d layouts=%d run=%d destroy=%d",
			unsafe.Offsetof(k.Init), unsafe.Offsetof(k.GetOutputLayouts), unsafe.Offsetof(k.Run), unsafe.Offsetof(k.Destroy))
	}
}
