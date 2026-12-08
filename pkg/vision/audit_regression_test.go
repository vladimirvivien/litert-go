package vision_test

import (
	"image"
	"math"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func TestAuditRegressionVision(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))

	// Reject NaN/Inf Mean & Std and unknown enum values.
	if _, _, err := vision.PreprocessFloat32(img, vision.Config{Width: 4, Height: 4, Std: [3]float32{float32(math.NaN()), 1, 1}}); err == nil {
		t.Fatal("expected NaN Std error")
	}
	if _, _, err := vision.PreprocessFloat32(img, vision.Config{Width: 4, Height: 4, Mean: [3]float32{float32(math.Inf(1)), 0, 0}, Std: [3]float32{1, 1, 1}}); err == nil {
		t.Fatal("expected Inf Mean error")
	}
	if _, _, err := vision.PreprocessUint8(img, vision.Config{Width: 4, Height: 4, ChannelOrder: vision.ChannelOrder(99)}); err == nil {
		t.Fatal("expected invalid ChannelOrder error")
	}
	if _, _, err := vision.PreprocessUint8(img, vision.Config{Width: 4, Height: 4, Interpolation: vision.Interpolation(99)}); err == nil {
		t.Fatal("expected invalid Interpolation error")
	}

	// Overflow guards.
	if _, err := vision.FromRGB(nil, 1<<30, 1<<30, 0); err == nil {
		t.Fatal("expected FromRGB overflow error")
	}
	if _, err := vision.FromRGBA(nil, 1<<30, 1<<30, 0); err == nil {
		t.Fatal("expected FromRGBA overflow error")
	}
	if _, err := vision.ArgmaxMask(nil, 1<<30, 1<<30, 4); err == nil {
		t.Fatal("expected ArgmaxMask overflow error")
	}

	// DecodeDetections filters NaN scores, skips NaN class, and rounds fractional classID.
	boxes := []float32{
		0.1, 0.1, 0.5, 0.5,
		0.2, 0.2, 0.6, 0.6,
		0.3, 0.3, 0.7, 0.7,
	}
	classes := []float32{0.0, float32(math.NaN()), 2.9999}
	scores := []float32{float32(math.NaN()), 0.9, 0.8}
	dets, err := vision.DecodeDetections(boxes, classes, scores, 3, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	if len(dets) != 1 || dets[0].ClassID != 3 {
		t.Fatalf("DecodeDetections = %+v, want single ClassID=3", dets)
	}

	// UnletterboxBox with NaN/Inf Scale returns input box unchanged.
	inBox := tensor.Box{YMin: 0.2, XMin: 0.2, YMax: 0.8, XMax: 0.8}
	if got := vision.UnletterboxBox(inBox, vision.LetterboxInfo{SrcWidth: 100, SrcHeight: 100, DstWidth: 100, DstHeight: 100, Scale: float32(math.NaN())}); got != inBox {
		t.Fatalf("UnletterboxBox(NaN scale) = %+v, want %+v", got, inBox)
	}
}
