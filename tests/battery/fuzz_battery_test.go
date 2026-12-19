package battery_test

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// FuzzParseModelMetadata fuzzes FlatBuffer TFLITE_METADATA decoding against
// arbitrary, truncated, cyclic, and out-of-bounds payloads to guarantee panic
// freedom and bounded resource usage.
func FuzzParseModelMetadata(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte("M001"))
	f.Add([]byte{0x0c, 0x00, 0x00, 0x00, 'M', '0', '0', '1', 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{
		0x10, 0x00, 0x00, 0x00, 'M', '0', '0', '1',
		0x06, 0x00, 0x08, 0x00, 0x04, 0x00, 0x00, 0x00,
		0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
	})
	f.Add([]byte{0xff, 0xff, 0xff, 0x7f, 'M', '0', '0', '1', 0xff, 0xff, 0xff, 0xff, 0x80, 0x00, 0x00, 0x00})
	f.Add(bytes.Repeat([]byte{0x04, 0x00, 0x00, 0x00}, 16))

	f.Fuzz(func(_ *testing.T, data []byte) {
		meta, err := litert.ParseModelMetadata(data)
		if err != nil || meta == nil {
			return
		}
		_, _ = meta.Labels()
		_, _ = meta.OutputLabels(0)
		_, _ = meta.InputNormalization(0)
		_, _ = meta.AssociatedFileByType("VOCABULARY")
	})
}

// FuzzParseDetectorMetadata fuzzes MediaPipe DETECTOR_METADATA ("V001")
// FlatBuffer decoding against arbitrary, truncated, cyclic, and out-of-bounds
// payloads to guarantee panic freedom and bounded resource usage.
func FuzzParseDetectorMetadata(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte("V001"))
	f.Add([]byte{0x0c, 0x00, 0x00, 0x00, 'V', '0', '0', '1', 0x00, 0x00, 0x00, 0x00})
	f.Add([]byte{
		0x10, 0x00, 0x00, 0x00, 'V', '0', '0', '1',
		0x06, 0x00, 0x08, 0x00, 0x04, 0x00, 0x00, 0x00,
		0x08, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
	})
	f.Add([]byte{0xff, 0xff, 0xff, 0x7f, 'V', '0', '0', '1', 0xff, 0xff, 0xff, 0xff, 0x80, 0x00, 0x00, 0x00})
	f.Add(bytes.Repeat([]byte{0x04, 0x00, 0x00, 0x00}, 16))

	f.Fuzz(func(_ *testing.T, data []byte) {
		_, _ = litert.ParseDetectorMetadata(data)
	})
}

// FuzzReadAssociatedFilesBytes fuzzes trailing ZIP archive extraction over
// arbitrary .tflite-like byte buffers.
func FuzzReadAssociatedFilesBytes(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte("TFL3notazip"))
	f.Add(buildSyntheticModelZIPSeed("labels.txt", []byte("cat\ndog\n")))
	f.Add(buildSyntheticModelZIPSeed("vocab.txt", []byte("[PAD]\n[UNK]\n[CLS]\n[SEP]\n")))
	// Truncated EOCD signature.
	f.Add([]byte{'P', 'K', 0x05, 0x06, 0, 0, 0, 0, 0xff, 0xff})

	f.Fuzz(func(_ *testing.T, data []byte) {
		_, _ = litert.ReadAssociatedFilesBytes(data)
	})
}

// FuzzDecodeWAVBytes fuzzes RIFF/WAVE decoding (8/16/24/32-bit PCM, IEEE float,
// WAVE_FORMAT_EXTENSIBLE, odd-sized chunks, and malformed headers) plus bounded
// mono downmixing and resampling.
func FuzzDecodeWAVBytes(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte("RIFF\x00\x00\x00\x00WAVE"))
	f.Add(buildSyntheticWAV(1, 1, 16000, 8, []byte{128, 255, 0, 64}))
	f.Add(buildSyntheticWAV(1, 2, 16000, 16, []byte{0, 0, 0xff, 0x7f, 0x00, 0x80, 0x01, 0x00}))
	f.Add(buildSyntheticWAV(1, 1, 8000, 24, []byte{0x00, 0x00, 0x7f, 0x00, 0x00, 0x80}))
	f.Add(buildSyntheticWAV(1, 1, 44100, 32, []byte{0, 0, 0, 0x7f, 0, 0, 0, 0x80}))
	f.Add(buildSyntheticWAV(3, 1, 16000, 32, []byte{0, 0, 0x80, 0x3f, 0, 0, 0x80, 0xbf}))
	f.Add(buildSyntheticExtensibleWAV(1, 1, 16000, 16, []byte{0x10, 0x00, 0xf0, 0xff}))

	f.Fuzz(func(_ *testing.T, data []byte) {
		pcm, err := audio.DecodeWAVBytes(data)
		if err != nil {
			return
		}
		// Keep downstream DSP bounded for fuzzer speed when fuzzed buffers are valid.
		if len(pcm.Samples) == 0 || len(pcm.Samples) > 2048 || pcm.Channels <= 0 || pcm.Channels > 8 {
			return
		}
		if pcm.SampleRate < 1000 || pcm.SampleRate > 96000 {
			return
		}
		mono := audio.ToMono(pcm.Samples, pcm.Channels)
		_ = audio.ResampleLinear(mono, pcm.SampleRate, 16000)
		_ = audio.PreparePCM(pcm, 16000)
	})
}

// FuzzVisionPreprocessAndPostprocess fuzzes image preprocessing modes,
// bounding-box coordinate transforms, cropping, detection decoding, and NMS
// across edge-case dimensions, ratios, and non-finite floating-point values.
func FuzzVisionPreprocessAndPostprocess(f *testing.F) {
	f.Add(8, 6, 4, 4, 0, 0, 0, false, float32(0.1), float32(0.2), float32(0.8), float32(0.9), float32(0.75), float32(0.5))
	f.Add(12, 4, 8, 8, 1, 1, 1, true, float32(-0.5), float32(0.0), float32(1.5), float32(1.0), float32(0.9), float32(0.3))
	f.Add(4, 12, 6, 6, 2, 0, 0, false, float32(math.NaN()), float32(0.1), float32(0.5), float32(0.5), float32(math.NaN()), float32(0.5))
	f.Add(0, 0, 4, 4, 1, 0, 0, false, float32(0.5), float32(0.5), float32(0.2), float32(0.2), float32(0.1), float32(0.0))

	f.Fuzz(func(t *testing.T,
		srcW, srcH, dstW, dstH int,
		mode, interp, order int,
		gray bool,
		yMin, xMin, yMax, xMax, score, iou float32,
	) {
		// Clamp positive dims to small canvases to keep fuzz iterations fast while
		// still exercising zero/negative rejection paths.
		if srcW > 24 {
			srcW = 1 + (srcW % 24)
		}
		if srcH > 24 {
			srcH = 1 + (srcH % 24)
		}
		if dstW > 24 {
			dstW = 1 + (dstW % 24)
		}
		if dstH > 24 {
			dstH = 1 + (dstH % 24)
		}

		var img image.Image
		if srcW > 0 && srcH > 0 {
			rgb := make([]byte, srcW*srcH*3)
			for i := range rgb {
				rgb[i] = byte((i * 37) % 256)
			}
			rgba, err := vision.FromRGB(rgb, srcW, srcH, 0)
			if err != nil {
				t.Fatalf("FromRGB(%dx%d) failed: %v", srcW, srcH, err)
			}
			img = rgba
		}

		cfg := vision.Config{
			Width:         dstW,
			Height:        dstH,
			ResizeMode:    vision.ResizeMode(mode),
			Interpolation: vision.Interpolation(interp),
			ChannelOrder:  vision.ChannelOrder(order),
			PadColor:      color.RGBA{R: 114, G: 114, B: 114, A: 255},
			Grayscale:     gray,
		}

		_, info, err := vision.PreprocessFloat32(img, cfg)
		_, _, _ = vision.PreprocessUint8(img, cfg)
		_, _, _ = vision.PreprocessInt8(img, cfg)

		box := tensor.Box{YMin: yMin, XMin: xMin, YMax: yMax, XMax: xMax}
		if err == nil {
			unboxed := vision.UnletterboxBox(box, info)
			if unboxed.YMin < 0 || unboxed.YMin > 1 || unboxed.XMin < 0 || unboxed.XMin > 1 ||
				unboxed.YMax < 0 || unboxed.YMax > 1 || unboxed.XMax < 0 || unboxed.XMax > 1 {
				t.Fatalf("UnletterboxBox out of [0,1]: %+v (in=%+v info=%+v)", unboxed, box, info)
			}
			_ = vision.CropBox(img, unboxed)
		}
		_ = vision.CropBox(img, box)

		dets, dErr := vision.DecodeDetections(
			[]float32{yMin, xMin, yMax, xMax, 0.1, 0.1, 0.9, 0.9},
			[]float32{0, float32(mode)},
			[]float32{score, 0.8},
			2,
			0.2,
		)
		if dErr == nil {
			_ = tensor.NMS(dets, iou)
			_ = tensor.NMSClassAgnostic(dets, iou)
		}
		_ = vision.ClassifyTopK([]float32{score, 0.5, float32(math.Inf(-1))}, []string{"a", "b"}, 2)
	})
}

// FuzzVisionRawVideoAdapters fuzzes raw RGB24, RGBA32, and YCbCr420 video
// frame adapters across overflow/invalid bounds and padded strides.
func FuzzVisionRawVideoAdapters(f *testing.F) {
	f.Add(bytes.Repeat([]byte{0x42}, 64), 4, 4, 0, 0)
	f.Add(bytes.Repeat([]byte{0x7f}, 128), 3, 5, 16, 4)
	f.Add([]byte{}, 0, 0, 0, 0)
	f.Add([]byte{1, 2, 3}, -1, 4, -4, -2)
	f.Add([]byte{1, 2, 3, 4}, math.MaxInt, 2, math.MaxInt, 0)

	f.Fuzz(func(_ *testing.T, data []byte, w, h, stride, cStride int) {
		if (w <= 0 || h <= 0 || w > 64 || h > 64) && len(data) < 64*64*4 {
			_, _ = vision.FromRGB(data, w, h, stride)
			_, _ = vision.FromRGBA(data, w, h, stride)
			_, _ = vision.FromYCbCr420(data, data, data, w, h, stride, cStride)
		}

		cw := 1 + int(uint(w)%24)
		ch := 1 + int(uint(h)%24)
		cs := -4 + int(uint(stride)%133)
		ccs := -4 + int(uint(cStride)%133)

		_, _ = vision.FromRGB(data, cw, ch, cs)
		_, _ = vision.FromRGBA(data, cw, ch, cs)
		_, _ = vision.FromYCbCr420(data, data, data, cw, ch, cs, ccs)
	})
}

func buildSyntheticModelZIPSeed(name string, content []byte) []byte {
	var buf bytes.Buffer
	buf.WriteString("TFL3dummyflatbufferpayload")
	zw := zip.NewWriter(&buf)
	w, err := zw.Create(name)
	if err == nil {
		_, _ = w.Write(content)
	}
	_ = zw.Close()
	return buf.Bytes()
}

func buildSyntheticWAV(audioFormat, channels uint16, sampleRate uint32, bitsPerSample uint16, payload []byte) []byte {
	var buf bytes.Buffer
	byteRate := sampleRate * uint32(channels) * uint32(bitsPerSample) / 8
	blockAlign := channels * bitsPerSample / 8
	riffSize := uint32(4 + 8 + 16 + 8 + len(payload))

	buf.WriteString("RIFF")
	_ = binary.Write(&buf, binary.LittleEndian, riffSize)
	buf.WriteString("WAVE")
	buf.WriteString("fmt ")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(16))
	_ = binary.Write(&buf, binary.LittleEndian, audioFormat)
	_ = binary.Write(&buf, binary.LittleEndian, channels)
	_ = binary.Write(&buf, binary.LittleEndian, sampleRate)
	_ = binary.Write(&buf, binary.LittleEndian, byteRate)
	_ = binary.Write(&buf, binary.LittleEndian, blockAlign)
	_ = binary.Write(&buf, binary.LittleEndian, bitsPerSample)
	buf.WriteString("data")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(payload)))
	buf.Write(payload)
	return buf.Bytes()
}

func buildSyntheticExtensibleWAV(subFormat, channels uint16, sampleRate uint32, bitsPerSample uint16, payload []byte) []byte {
	var buf bytes.Buffer
	byteRate := sampleRate * uint32(channels) * uint32(bitsPerSample) / 8
	blockAlign := channels * bitsPerSample / 8
	riffSize := uint32(4 + 8 + 40 + 8 + len(payload))

	buf.WriteString("RIFF")
	_ = binary.Write(&buf, binary.LittleEndian, riffSize)
	buf.WriteString("WAVE")
	buf.WriteString("fmt ")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(40))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(0xFFFE))
	_ = binary.Write(&buf, binary.LittleEndian, channels)
	_ = binary.Write(&buf, binary.LittleEndian, sampleRate)
	_ = binary.Write(&buf, binary.LittleEndian, byteRate)
	_ = binary.Write(&buf, binary.LittleEndian, blockAlign)
	_ = binary.Write(&buf, binary.LittleEndian, bitsPerSample)
	_ = binary.Write(&buf, binary.LittleEndian, uint16(22))
	_ = binary.Write(&buf, binary.LittleEndian, bitsPerSample)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(0))
	_ = binary.Write(&buf, binary.LittleEndian, subFormat)
	buf.Write([]byte{0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71})
	buf.WriteString("data")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(payload)))
	buf.Write(payload)
	return buf.Bytes()
}
