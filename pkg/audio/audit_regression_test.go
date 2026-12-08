package audio_test

import (
	"bytes"
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
)

func TestAuditRegressionAudio(t *testing.T) {
	// 1. FFTLength == 1, NaN/Inf bounds, and MelHighHz > Nyquist must error cleanly.
	if _, err := audio.NewMelExtractor(audio.MelConfig{
		SampleRate: 16000, FrameLength: 1, HopLength: 1, FFTLength: 1, NumMelBins: 4,
	}); err == nil {
		t.Fatal("expected FFTLength=1 error")
	}
	if _, err := audio.NewMelExtractor(audio.MelConfig{
		SampleRate: 8000, FrameLength: 256, HopLength: 128, FFTLength: 256, NumMelBins: 32, MelHighHz: 7500,
	}); err == nil {
		t.Fatal("expected MelHighHz > Nyquist error")
	}
	if _, err := audio.NewMelExtractor(audio.MelConfig{
		SampleRate: 16000, FrameLength: 256, HopLength: 128, FFTLength: 256, NumMelBins: 32, LogFloor: math.NaN(),
	}); err == nil {
		t.Fatal("expected NaN LogFloor error")
	}

	// 2. NumFrames + ExtractInto matches Extract bit-for-bit.
	ex, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
	if err != nil {
		t.Fatal(err)
	}
	samples := make([]float32, 3200)
	for i := range samples {
		samples[i] = float32(math.Sin(2.0 * math.Pi * 440.0 * float64(i) / 16000.0))
	}
	wantFeats, wantFrames := ex.Extract(samples)
	if got := ex.NumFrames(len(samples)); got != wantFrames {
		t.Fatalf("NumFrames = %d, want %d", got, wantFrames)
	}
	dst := make([]float32, wantFrames*ex.Config().NumMelBins)
	gotFrames, err := ex.ExtractInto(dst, samples)
	if err != nil || gotFrames != wantFrames || !slices.Equal(dst, wantFeats) {
		t.Fatalf("ExtractInto mismatch: frames=%d err=%v", gotFrames, err)
	}
	if _, err := ex.ExtractInto(dst[:10], samples); err == nil {
		t.Fatal("expected short dst error in ExtractInto")
	}

	// 3. WAVE_FORMAT_EXTENSIBLE with invalid SubFormat GUID tail must be rejected.
	var body bytes.Buffer
	body.WriteString("WAVEfmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(40))
	_ = binary.Write(&body, binary.LittleEndian, uint16(0xFFFE))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1))
	_ = binary.Write(&body, binary.LittleEndian, uint32(16000))
	_ = binary.Write(&body, binary.LittleEndian, uint32(32000))
	_ = binary.Write(&body, binary.LittleEndian, uint16(2))
	_ = binary.Write(&body, binary.LittleEndian, uint16(16))
	_ = binary.Write(&body, binary.LittleEndian, uint16(22))
	_ = binary.Write(&body, binary.LittleEndian, uint16(16))
	_ = binary.Write(&body, binary.LittleEndian, uint32(0))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1)) // claims PCM in first 2 bytes...
	body.Write(make([]byte, 14))                            // ...but wrong GUID tail!
	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, uint32(4))
	body.Write([]byte{0, 0, 0, 0})

	var riff bytes.Buffer
	riff.WriteString("RIFF")
	_ = binary.Write(&riff, binary.LittleEndian, uint32(body.Len()))
	riff.Write(body.Bytes())
	if _, err := audio.DecodeWAVBytes(riff.Bytes()); err == nil {
		t.Fatal("expected WAVE_FORMAT_EXTENSIBLE invalid GUID error")
	}

	// 4. PreparePCM edge cases: negative channels and mono same-rate clone independence.
	if out := audio.PreparePCM(audio.PCM{Samples: []float32{1, 2}, SampleRate: 16000, Channels: -1}, 16000); out != nil {
		t.Fatalf("negative channels PreparePCM = %v, want nil", out)
	}
	orig := []float32{0.25, -0.5}
	cloned := audio.PreparePCM(audio.PCM{Samples: orig, SampleRate: 16000, Channels: 1}, 16000)
	orig[0] = 99
	if len(cloned) != 2 || cloned[0] != 0.25 {
		t.Fatalf("PreparePCM mono same-rate aliased source slice: %v", cloned)
	}
}
