package litert

import (
	"encoding/binary"
	"fmt"
	"math"
)

// EncodedStringTensorSize computes the exact byte length of vals encoded in
// the standard TFLite/LiteRT dynamic string tensor buffer format.
func EncodedStringTensorSize(vals []string) (int, error) {
	if int64(len(vals)) > (math.MaxInt32/4)-2 {
		return 0, &Error{Op: "EncodedStringTensorSize", Sentinel: ErrInvalidArgument, Msg: "string count overflows 32-bit offset table"}
	}
	total := int64(len(vals)+2) * 4
	for i, s := range vals {
		if int64(len(s)) > int64(math.MaxInt32)-total {
			return 0, &Error{Op: "EncodedStringTensorSize", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("string payload overflow at index %d", i)}
		}
		total += int64(len(s))
	}
	return int(total), nil
}

// EncodeStringTensorInto encodes vals into pre-allocated dst using the TFLite
// dynamic string wire format ([int32 count][int32 off_0..off_N][UTF-8 bytes])
// and returns the number of bytes written.
func EncodeStringTensorInto(dst []byte, vals []string) (int, error) {
	total, err := EncodedStringTensorSize(vals)
	if err != nil {
		return 0, err
	}
	return encodeStringTensorChecked(dst, vals, total)
}

func encodeStringTensorChecked(dst []byte, vals []string, total int) (int, error) {
	if len(dst) < total {
		return 0, &Error{
			Op:       "EncodeStringTensorInto",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("destination length %d smaller than encoded string tensor size %d", len(dst), total),
		}
	}
	binary.LittleEndian.PutUint32(dst[0:4], uint32(len(vals)))
	off := (len(vals) + 2) * 4
	binary.LittleEndian.PutUint32(dst[4:8], uint32(off))
	for i, s := range vals {
		copy(dst[off:off+len(s)], s)
		off += len(s)
		binary.LittleEndian.PutUint32(dst[8+i*4:12+i*4], uint32(off))
	}
	return total, nil
}

// EncodeStringTensor serializes vals into a newly allocated byte slice using
// the TFLite/LiteRT dynamic string tensor format.
func EncodeStringTensor(vals []string) ([]byte, error) {
	total, err := EncodedStringTensorSize(vals)
	if err != nil {
		return nil, err
	}
	out := make([]byte, total)
	if _, err = encodeStringTensorChecked(out, vals, total); err != nil {
		return nil, err
	}
	return out, nil
}

// DecodeStringTensor validates and decodes raw TFLite/LiteRT dynamic string
// buffer bytes into independent Go strings.
func DecodeStringTensor(raw []byte) ([]string, error) {
	if len(raw) < 8 {
		return nil, &Error{
			Op:       "DecodeStringTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("string tensor buffer too short (%d < 8)", len(raw)),
		}
	}
	count32 := int32(binary.LittleEndian.Uint32(raw[0:4]))
	if count32 < 0 {
		return nil, &Error{
			Op:       "DecodeStringTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("negative string count %d", count32),
		}
	}
	count := int(count32)
	if int64(count) > (math.MaxInt32/4)-2 {
		return nil, &Error{Op: "DecodeStringTensor", Sentinel: ErrInvalidArgument, Msg: "string count overflows offset table"}
	}
	headerBytes := (count + 2) * 4
	if headerBytes > len(raw) {
		return nil, &Error{
			Op:       "DecodeStringTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("string header (%d bytes) exceeds buffer length (%d bytes)", headerBytes, len(raw)),
		}
	}

	prev := int(int32(binary.LittleEndian.Uint32(raw[4:8])))
	if prev < headerBytes || prev > len(raw) {
		return nil, &Error{
			Op:       "DecodeStringTensor",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("invalid initial string offset %d (header=%d len=%d)", prev, headerBytes, len(raw)),
		}
	}

	out := make([]string, count)
	for i := range count {
		next := int(int32(binary.LittleEndian.Uint32(raw[8+i*4 : 12+i*4])))
		if next < prev || next > len(raw) {
			return nil, &Error{
				Op:       "DecodeStringTensor",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("invalid string offset %d at index %d (prev=%d len=%d)", next, i, prev, len(raw)),
			}
		}
		out[i] = string(raw[prev:next])
		prev = next
	}
	return out, nil
}

// WriteStrings validates that b has ElementString type and encodes vals directly
// into b's packed native memory.
func (b *TensorBuffer) WriteStrings(vals []string) error {
	if !b.valid() {
		return ErrClosed
	}
	if err := b.ensureMeta(); err != nil {
		return err
	}
	if b.cachedType.ElementType != ElementString {
		return &Error{
			Op:       "TensorBuffer.WriteStrings",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("tensor element type %s does not match ElementString", b.cachedType.ElementType),
		}
	}
	size, err := EncodedStringTensorSize(vals)
	if err != nil {
		return err
	}
	packed, err := b.PackedSize()
	if err != nil {
		return err
	}
	if uint64(size) > packed {
		return &Error{
			Op:       "TensorBuffer.WriteStrings",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("encoded string byte length %d exceeds buffer packed size %d", size, packed),
		}
	}
	return b.ViewBytesWrite(func(dst []byte) error {
		_, encErr := encodeStringTensorChecked(dst, vals, size)
		return encErr
	})
}

// ReadStrings validates that b has ElementString type and decodes strings from
// b's packed native memory.
func (b *TensorBuffer) ReadStrings() ([]string, error) {
	if !b.valid() {
		return nil, ErrClosed
	}
	if err := b.ensureMeta(); err != nil {
		return nil, err
	}
	if b.cachedType.ElementType != ElementString {
		return nil, &Error{
			Op:       "TensorBuffer.ReadStrings",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("tensor element type %s does not match ElementString", b.cachedType.ElementType),
		}
	}
	var out []string
	if err := b.ViewBytesRead(func(data []byte) error {
		var decErr error
		out, decErr = DecodeStringTensor(data)
		return decErr
	}); err != nil {
		return nil, err
	}
	return out, nil
}
