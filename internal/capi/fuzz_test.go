package capi

import (
	"slices"
	"testing"
)

// FuzzCAPILayoutAndCodecs fuzzes ABI layout, ranked tensor type, quantization,
// API version, and runtime ABI semver codecs for panic freedom and round-trip
// fidelity.
func FuzzCAPILayoutAndCodecs(f *testing.F) {
	f.Add([]byte{}, "")
	f.Add(make([]byte, LayoutSize), "1.0.0")
	f.Add(make([]byte, RankedTensorTypeSize), "1.7.0")
	f.Add(make([]byte, QuantizationPerTensorSize), "1.5.2-rc1")
	f.Add(make([]byte, APIVersionSize), "1.6.0+build.42")
	f.Add([]byte{0x82, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00}, "2.0.0")
	f.Add([]byte{0xff, 0xff, 0xff, 0xff}, "1.99.0")

	if encoded, err := EncodeLayout(Layout{
		Rank:       2,
		HasStrides: true,
		Dimensions: []int32{1, 768},
		Strides:    []uint32{3072, 4},
	}); err == nil {
		f.Add(encoded, "1.7.0")
	}
	if encoded, err := EncodeRankedTensorTypeLayout(1, Layout{
		Rank:       3,
		HasStrides: true,
		Dimensions: []int32{1, 224, 224},
		Strides:    []uint32{200704, 896, 4},
	}); err == nil {
		f.Add(encoded, "1.4.0")
	}

	f.Fuzz(func(t *testing.T, data []byte, abi string) {
		if layout, err := DecodeLayout(data); err == nil {
			reencoded, encErr := EncodeLayout(layout)
			if encErr != nil {
				t.Fatalf("EncodeLayout failed after valid DecodeLayout(%+v): %v", layout, encErr)
			}
			if len(reencoded) != LayoutSize {
				t.Fatalf("EncodeLayout length = %d, want %d", len(reencoded), LayoutSize)
			}
			roundtrip, decErr := DecodeLayout(reencoded)
			if decErr != nil {
				t.Fatalf("DecodeLayout failed on reencoded layout: %v", decErr)
			}
			if roundtrip.Rank != layout.Rank ||
				roundtrip.HasStrides != layout.HasStrides ||
				!slices.Equal(roundtrip.Dimensions, layout.Dimensions) ||
				!slices.Equal(roundtrip.Strides, layout.Strides) {
				t.Fatalf("layout round-trip mismatch: got %+v, want %+v", roundtrip, layout)
			}
		}

		if elemType, layout, err := DecodeRankedTensorType(data); err == nil {
			reencoded, encErr := EncodeRankedTensorTypeLayout(elemType, layout)
			if encErr != nil {
				t.Fatalf("EncodeRankedTensorTypeLayout failed after valid decode: %v", encErr)
			}
			if len(reencoded) != RankedTensorTypeSize {
				t.Fatalf("EncodeRankedTensorTypeLayout length = %d, want %d", len(reencoded), RankedTensorTypeSize)
			}
			gotElem, gotLayout, decErr := DecodeRankedTensorType(reencoded)
			if decErr != nil {
				t.Fatalf("DecodeRankedTensorType failed on reencoded buffer: %v", decErr)
			}
			if gotElem != elemType ||
				gotLayout.Rank != layout.Rank ||
				gotLayout.HasStrides != layout.HasStrides ||
				!slices.Equal(gotLayout.Dimensions, layout.Dimensions) ||
				!slices.Equal(gotLayout.Strides, layout.Strides) {
				t.Fatalf("ranked tensor type round-trip mismatch: got (%d, %+v), want (%d, %+v)", gotElem, gotLayout, elemType, layout)
			}
		}

		_, _, _ = DecodePerTensorQuantization(data)
		_, _, _, _ = DecodeAPIVersion(data)

		if major, minor, _, err := ParseABIVersion(abi); err == nil {
			slots, ok := runtimeTableSlotCount(major, minor)
			if major == 1 && minor >= 0 && (!ok || slots < RuntimeTableSlotsV1_0) {
				t.Fatalf("runtimeTableSlotCount(%d, %d) = (%d, %v), want >= %d and ok=true", major, minor, slots, ok, RuntimeTableSlotsV1_0)
			}
		}
	})
}
