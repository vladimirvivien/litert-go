package litert

import (
	"encoding/binary"
	"errors"
	"slices"
	"testing"
)

func TestStringTensorCodec(t *testing.T) {
	cases := []struct {
		name string
		in   []string
	}{
		{name: "empty", in: []string{}},
		{name: "single_empty", in: []string{""}},
		{name: "mixed_utf8", in: []string{"", "hello", "🚀 UTF-8", "litert-go", ""}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, err := EncodeStringTensor(tc.in)
			if err != nil {
				t.Fatalf("EncodeStringTensor: %v", err)
			}
			got, err := DecodeStringTensor(raw)
			if err != nil {
				t.Fatalf("DecodeStringTensor: %v", err)
			}
			if !slices.Equal(got, tc.in) {
				t.Fatalf("DecodeStringTensor = %q, want %q", got, tc.in)
			}
		})
	}

	// Allocation-free EncodeStringTensorInto.
	sample := []string{"alpha", "beta", "gamma"}
	need, err := EncodedStringTensorSize(sample)
	if err != nil {
		t.Fatal(err)
	}
	dst := make([]byte, need)
	allocs := testing.AllocsPerRun(50, func() {
		n, encErr := EncodeStringTensorInto(dst, sample)
		if encErr != nil || n != need {
			t.Fatalf("EncodeStringTensorInto = %d, %v", n, encErr)
		}
	})
	if allocs != 0 {
		t.Fatalf("EncodeStringTensorInto allocated %.2f allocs/op, want 0", allocs)
	}
	if _, shortErr := EncodeStringTensorInto(make([]byte, need-1), sample); !errors.Is(shortErr, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on short dst, got %v", shortErr)
	}
}

func TestStringTensorDecoderAdversarialBounds(t *testing.T) {
	makeRaw := func(words ...uint32) []byte {
		b := make([]byte, len(words)*4)
		for i, w := range words {
			binary.LittleEndian.PutUint32(b[i*4:], w)
		}
		return b
	}

	badPayloads := []struct {
		name string
		raw  []byte
	}{
		{"nil", nil},
		{"short_4", []byte{0, 0, 0, 0}},
		{"negative_count", makeRaw(0xffffffff, 8)},
		{"count_overflow", makeRaw(0x7fffffff, 8)},
		{"header_exceeds_buf", makeRaw(3, 16, 16, 16)},
		{"offset0_before_header", makeRaw(1, 8, 12, 0)},
		{"offset0_past_end", makeRaw(1, 20, 20, 0)},
		{"decreasing_offset", makeRaw(2, 16, 18, 17, 0)},
		{"offsetN_past_end", makeRaw(1, 12, 99, 0)},
	}
	for _, tc := range badPayloads {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := DecodeStringTensor(tc.raw); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("DecodeStringTensor(%s): expected ErrInvalidArgument, got %v", tc.name, err)
			}
		})
	}

	// Buffer guards.
	var nilBuf *TensorBuffer
	if err := nilBuf.WriteStrings([]string{"x"}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil WriteStrings: expected ErrClosed, got %v", err)
	}
	if _, err := nilBuf.ReadStrings(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil ReadStrings: expected ErrClosed, got %v", err)
	}
}
