package tensor

import (
	"fmt"
	"math"
	"strconv"
)

// Float16 represents an IEEE 754 binary16 half-precision floating-point value.
// Using a distinct named type separates half-precision tensors from uint16
// at compile time.
type Float16 uint16

// Float16FromBits constructs a Float16 from its raw IEEE 754 binary16 bit pattern.
func Float16FromBits(bits uint16) Float16 {
	return Float16(bits)
}

// Float16FromFloat32 converts f to Float16 using IEEE 754 round-to-nearest-ties-to-even.
func Float16FromFloat32(f float32) Float16 {
	bits := math.Float32bits(f)
	sign16 := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF)
	mant := bits & 0x007FFFFF

	if exp == 0xFF {
		if mant == 0 {
			return Float16(sign16 | 0x7C00)
		}
		// Preserve sign and upper NaN payload while setting quiet bit (0x0200).
		return Float16(sign16 | 0x7E00 | uint16(mant>>13))
	}

	unbiased := exp - 127
	if unbiased > 15 {
		return Float16(sign16 | 0x7C00)
	}

	if unbiased >= -14 {
		val := (uint32(unbiased+15) << 10) | (mant >> 13)
		rem := mant & 0x1FFF
		if rem > 0x1000 || (rem == 0x1000 && (val&1) != 0) {
			val++
		}
		return Float16(sign16 | uint16(val))
	}

	if unbiased < -25 {
		return Float16(sign16)
	}

	// Subnormal range: represent sig * 2^(unbiased - 23) in units of 2^-24.
	sig := uint32(0x00800000) | mant
	shift := uint(-1 - unbiased) // 14..24
	half := uint32(1) << (shift - 1)
	q := sig >> shift
	rem := sig & ((uint32(1) << shift) - 1)
	if rem > half || (rem == half && (q&1) != 0) {
		q++
	}
	return Float16(sign16 | uint16(q))
}

// Bits returns the raw IEEE 754 binary16 bit representation.
func (h Float16) Bits() uint16 {
	return uint16(h)
}

// Float32 promotes h to float32 losslessly.
func (h Float16) Float32() float32 {
	bits := uint32(h)
	sign32 := (bits & 0x8000) << 16
	exp16 := (bits >> 10) & 0x1F
	frac16 := bits & 0x03FF

	switch exp16 {
	case 0:
		if frac16 == 0 {
			return math.Float32frombits(sign32)
		}
		exp32 := uint32(127 - 14)
		m := frac16
		for (m & 0x0400) == 0 {
			m <<= 1
			exp32--
		}
		m &= 0x03FF
		return math.Float32frombits(sign32 | (exp32 << 23) | (m << 13))
	case 0x1F:
		if frac16 == 0 {
			return math.Float32frombits(sign32 | 0x7F800000)
		}
		return math.Float32frombits(sign32 | 0x7FC00000 | (frac16 << 13))
	default:
		exp32 := exp16 + (127 - 15)
		return math.Float32frombits(sign32 | (exp32 << 23) | (frac16 << 13))
	}
}

// IsNaN reports whether h is a binary16 NaN.
func (h Float16) IsNaN() bool {
	return (h & 0x7FFF) > 0x7C00
}

// IsInf reports whether h is infinity, matching math.IsInf sign semantics.
func (h Float16) IsInf(sign int) bool {
	return (sign >= 0 && h == 0x7C00) || (sign <= 0 && h == 0xFC00)
}

// String formats h as a decimal float string.
func (h Float16) String() string {
	return strconv.FormatFloat(float64(h.Float32()), 'g', -1, 32)
}

func errSliceLenMismatch(dstLen, srcLen int) error {
	return fmt.Errorf("tensor: dst length %d != src length %d", dstLen, srcLen)
}

// Float32ToFloat16 converts src into a newly allocated Float16 slice.
func Float32ToFloat16(src []float32) []Float16 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]Float16, len(src))
	_ = Float32ToFloat16Into(dst, src)
	return dst
}

// Float32ToFloat16Into converts src into pre-allocated dst without allocating.
func Float32ToFloat16Into(dst []Float16, src []float32) error {
	if len(dst) != len(src) {
		return errSliceLenMismatch(len(dst), len(src))
	}
	if len(src) == 0 {
		return nil
	}
	_ = dst[len(src)-1]
	for i, v := range src {
		dst[i] = Float16FromFloat32(v)
	}
	return nil
}

// Float16ToFloat32 promotes src into a newly allocated float32 slice.
func Float16ToFloat32(src []Float16) []float32 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]float32, len(src))
	_ = Float16ToFloat32Into(dst, src)
	return dst
}

// Float16ToFloat32Into promotes src into pre-allocated dst without allocating.
func Float16ToFloat32Into(dst []float32, src []Float16) error {
	if len(dst) != len(src) {
		return errSliceLenMismatch(len(dst), len(src))
	}
	if len(src) == 0 {
		return nil
	}
	_ = dst[len(src)-1]
	for i, v := range src {
		dst[i] = v.Float32()
	}
	return nil
}

// BFloat16 represents a Google Brain 16-bit floating-point value (8 exponent
// bits, 7 explicit mantissa bits).
type BFloat16 uint16

// BFloat16FromBits constructs a BFloat16 from its raw 16-bit pattern.
func BFloat16FromBits(bits uint16) BFloat16 {
	return BFloat16(bits)
}

// BFloat16FromFloat32 converts f to BFloat16 using round-to-nearest-ties-to-even.
func BFloat16FromFloat32(f float32) BFloat16 {
	bits := math.Float32bits(f)
	abs := bits & 0x7FFFFFFF
	if abs > 0x7F800000 {
		// Quiet NaN so discarding lower bits never turns a NaN into Inf.
		return BFloat16(uint16(bits>>16) | 0x0040)
	}
	if abs == 0x7F800000 {
		return BFloat16(bits >> 16)
	}
	roundingBias := uint32(0x7FFF) + ((bits >> 16) & 1)
	return BFloat16((bits + roundingBias) >> 16)
}

// Bits returns the raw 16-bit bfloat16 representation.
func (b BFloat16) Bits() uint16 {
	return uint16(b)
}

// Float32 promotes b to float32 losslessly by zero-extending the lower 16 bits.
func (b BFloat16) Float32() float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// IsNaN reports whether b is a bfloat16 NaN.
func (b BFloat16) IsNaN() bool {
	return (b & 0x7FFF) > 0x7F80
}

// IsInf reports whether b is infinity, matching math.IsInf sign semantics.
func (b BFloat16) IsInf(sign int) bool {
	return (sign >= 0 && b == 0x7F80) || (sign <= 0 && b == 0xFF80)
}

// String formats b as a decimal float string.
func (b BFloat16) String() string {
	return strconv.FormatFloat(float64(b.Float32()), 'g', -1, 32)
}

// Float32ToBFloat16 converts src into a newly allocated BFloat16 slice.
func Float32ToBFloat16(src []float32) []BFloat16 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]BFloat16, len(src))
	_ = Float32ToBFloat16Into(dst, src)
	return dst
}

// Float32ToBFloat16Into converts src into pre-allocated dst without allocating.
func Float32ToBFloat16Into(dst []BFloat16, src []float32) error {
	if len(dst) != len(src) {
		return errSliceLenMismatch(len(dst), len(src))
	}
	if len(src) == 0 {
		return nil
	}
	_ = dst[len(src)-1]
	for i, v := range src {
		dst[i] = BFloat16FromFloat32(v)
	}
	return nil
}

// BFloat16ToFloat32 promotes src into a newly allocated float32 slice.
func BFloat16ToFloat32(src []BFloat16) []float32 {
	if len(src) == 0 {
		return nil
	}
	dst := make([]float32, len(src))
	_ = BFloat16ToFloat32Into(dst, src)
	return dst
}

// BFloat16ToFloat32Into promotes src into pre-allocated dst without allocating.
func BFloat16ToFloat32Into(dst []float32, src []BFloat16) error {
	if len(dst) != len(src) {
		return errSliceLenMismatch(len(dst), len(src))
	}
	if len(src) == 0 {
		return nil
	}
	_ = dst[len(src)-1]
	for i, v := range src {
		dst[i] = v.Float32()
	}
	return nil
}
