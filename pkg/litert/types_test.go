package litert

import (
	"testing"
	"unsafe"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestElementTypeAndTensorType(t *testing.T) {
	tests := []struct {
		elem     ElementType
		wantStr  string
		wantSize int
		wantOK   bool
	}{
		{ElementFloat32, "f32", 4, true},
		{ElementUInt8, "u8", 1, true},
		{ElementInt8, "i8", 1, true},
		{ElementFloat16, "f16", 2, true},
		{ElementBFloat16, "bf16", 2, true},
		{ElementFloat64, "f64", 8, true},
		{ElementUInt16, "u16", 2, true},
		{ElementUInt32, "u32", 4, true},
		{ElementUInt64, "u64", 8, true},
		{ElementComplex128, "c128", 16, true},
		{ElementFloat8E4M3FN, "f8e4m3fn", 1, true},
		{ElementInt4, "i4", 0, false},
		{ElementString, "string", 0, false},
	}

	for _, tc := range tests {
		if got := tc.elem.String(); got != tc.wantStr {
			t.Errorf("ElementType(%d).String() = %q, want %q", tc.elem, got, tc.wantStr)
		}
		sz, ok := tc.elem.ByteSize()
		if sz != tc.wantSize || ok != tc.wantOK {
			t.Errorf("ElementType(%d).ByteSize() = (%d, %v), want (%d, %v)", tc.elem, sz, ok, tc.wantSize, tc.wantOK)
		}
	}

	tt := TensorType{ElementType: ElementUInt8, Shape: tensor.Shape{1, 224, 224, 3}}
	if tt.IsDynamic() {
		t.Fatal("static shape reported dynamic")
	}
	if n, ok := tt.NumElements(); !ok || n != 224*224*3 {
		t.Fatalf("NumElements = (%d, %v)", n, ok)
	}
	if sz, ok := tt.ByteSize(); !ok || sz != 224*224*3 {
		t.Fatalf("ByteSize = (%d, %v)", sz, ok)
	}
	if got := tt.String(); got != "u8[1, 224, 224, 3]" {
		t.Fatalf("TensorType.String() = %q", got)
	}
	sp := TensorSpec{Name: "image", Type: tt}
	if got := sp.String(); got != "image: u8[1, 224, 224, 3]" {
		t.Fatalf("TensorSpec.String() = %q", got)
	}
	if err := tensor.CheckDims(sp, 1, -1, -1, 3); err != nil {
		t.Fatalf("CheckDims(sp): %v", err)
	}

	dyn := TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{-1, 10}}
	if !dyn.IsDynamic() {
		t.Fatal("negative dim should report dynamic")
	}
	if _, ok := dyn.ByteSize(); ok {
		t.Fatal("dynamic tensor ByteSize should report false")
	}
	if got := dyn.String(); got != "f32[?, 10]" {
		t.Fatalf("dynamic TensorType.String() = %q", got)
	}

	unranked := TensorType{ElementType: ElementFloat32, Unranked: true}
	if !unranked.IsDynamic() || unranked.String() != "f32[*]" {
		t.Fatalf("unranked TensorType = %+v (%q)", unranked, unranked.String())
	}

	scalar := TensorType{ElementType: ElementFloat32}
	if n, ok := scalar.NumElements(); !ok || n != 1 {
		t.Fatalf("scalar NumElements = (%d, %v), want (1, true)", n, ok)
	}
}

func TestAllocAlignedBytes(t *testing.T) {
	if AllocAlignedBytes(0) != nil {
		t.Fatal("expected nil for zero size")
	}
	for _, n := range []int{1, 17, 64, 1024, 4099} {
		b := AllocAlignedBytes(n)
		if len(b) != n || cap(b) != n {
			t.Fatalf("AllocAlignedBytes(%d) len=%d cap=%d", n, len(b), cap(b))
		}
		addr := uintptr(unsafe.Pointer(&b[0]))
		if addr%HostMemoryAlignment != 0 {
			t.Fatalf("AllocAlignedBytes(%d) not 64-byte aligned: %#x", n, addr)
		}
	}
}

func TestBufferTypeUserCustomAndVendorConstants(t *testing.T) {
	if BufferOpenVINO != BufferUserCustom {
		t.Fatalf("BufferOpenVINO = %d, want %d", BufferOpenVINO, BufferUserCustom)
	}
	tests := []struct {
		bt         BufferType
		wantStr    string
		wantCustom bool
	}{
		{BufferType(99), "BufferType(99)", false},
		{BufferUserCustom, "user_custom", true},
		{BufferOpenVINO, "user_custom", true},
		{BufferNvidiaCUDA, "nvidia_cuda", true},
		{BufferAppleCoreAI, "apple_coreai", true},
		{BufferUserCustomEnd, "BufferType(199)", true},
		{BufferType(200), "BufferType(200)", false},
	}
	for _, tc := range tests {
		if got := tc.bt.String(); got != tc.wantStr {
			t.Errorf("BufferType(%d).String() = %q, want %q", tc.bt, got, tc.wantStr)
		}
		if got := tc.bt.IsUserCustom(); got != tc.wantCustom {
			t.Errorf("BufferType(%d).IsUserCustom() = %v, want %v", tc.bt, got, tc.wantCustom)
		}
	}
}
