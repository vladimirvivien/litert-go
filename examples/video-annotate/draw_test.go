package main

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func TestAnnotateStream(t *testing.T) {
	t.Run("processes frames and draws boxes onto rgba output", func(t *testing.T) {
		const w, h = 64, 48
		frameBytes := w * h * 3
		rawIn := make([]byte, frameBytes*2)
		for i := range rawIn {
			rawIn[i] = 16
		}

		detect := func(_ *image.RGBA) ([]tensor.Detection, vision.LetterboxInfo, error) {
			return []tensor.Detection{
				{
					Box:     tensor.Box{YMin: 0.25, XMin: 0.25, YMax: 0.75, XMax: 0.75},
					ClassID: 0,
					Score:   0.92,
				},
			}, vision.LetterboxInfo{}, nil
		}

		var out bytes.Buffer
		frames, dets, err := annotateStream(bytes.NewReader(rawIn), &out, w, h, detect, []string{"car"})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if frames != 2 || dets != 2 {
			t.Fatalf("frames=%d dets=%d, want 2 and 2", frames, dets)
		}
		wantBytes := 2 * w * h * 4
		if out.Len() != wantBytes {
			t.Fatalf("output bytes = %d, want %d", out.Len(), wantBytes)
		}

		// Verify detection border pixels in classColor(0) appear in output RGBA stream.
		c := classColor(0)
		pix := out.Bytes()
		painted := 0
		for off := 0; off+3 < len(pix); off += 4 {
			if pix[off] == c.R && pix[off+1] == c.G && pix[off+2] == c.B && pix[off+3] == c.A {
				painted++
			}
		}
		if painted == 0 {
			t.Fatalf("expected non-zero painted box pixels in annotated RGBA output")
		}
	})

	t.Run("empty input exits cleanly with zero frames", func(t *testing.T) {
		var out bytes.Buffer
		frames, dets, err := annotateStream(bytes.NewReader(nil), &out, 64, 48, nil, nil)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if frames != 0 || dets != 0 || out.Len() != 0 {
			t.Fatalf("got frames=%d dets=%d len=%d, want all zero", frames, dets, out.Len())
		}
	})

	t.Run("propagates detector error", func(t *testing.T) {
		wantErr := errors.New("boom")
		rawIn := make([]byte, 32*24*3)
		detect := func(_ *image.RGBA) ([]tensor.Detection, vision.LetterboxInfo, error) {
			return nil, vision.LetterboxInfo{}, wantErr
		}
		var out bytes.Buffer
		_, _, err := annotateStream(bytes.NewReader(rawIn), &out, 32, 24, detect, nil)
		if !errors.Is(err, wantErr) {
			t.Fatalf("err = %v, want %v", err, wantErr)
		}
	})
}

func TestDrawDetection(t *testing.T) {
	c := color.RGBA{R: 34, G: 197, B: 94, A: 255}

	t.Run("interior box paints border and pill", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 320, 240))
		drawDetection(img, tensor.Box{YMin: 0.25, XMin: 0.25, YMax: 0.75, XMax: 0.75}, "car", 0.91, c)

		if countColorPixels(img, c) == 0 {
			t.Fatalf("expected non-zero pixels painted in detection color")
		}
		white := color.RGBA{R: 255, G: 255, B: 255, A: 255}
		if countColorPixels(img, white) == 0 {
			t.Fatalf("expected non-zero white bitmap label pixels")
		}
	})

	t.Run("top edge and full frame stay in bounds", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 640, 480))
		drawDetection(img, tensor.Box{YMin: 0, XMin: 0, YMax: 1, XMax: 1}, "person", 0.88, c)
		if countColorPixels(img, c) == 0 {
			t.Fatalf("expected non-zero painted pixels for full-frame box")
		}
	})

	t.Run("degenerate and out-of-range boxes do not panic", func(t *testing.T) {
		img := image.NewRGBA(image.Rect(0, 0, 160, 120))
		drawDetection(img, tensor.Box{YMin: 0.5, XMin: 0.5, YMax: 0.5, XMax: 0.5}, "empty", 0.5, c)
		drawDetection(img, tensor.Box{YMin: -1, XMin: -1, YMax: 2, XMax: 2}, "oversize", 0.7, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		drawDetection(nil, tensor.Box{YMin: 0, XMin: 0, YMax: 1, XMax: 1}, "nil", 0.5, c)
	})
}

func TestClassColorAndSplitLabels(t *testing.T) {
	if classColor(-1) != classColor(len(detectionPalette)-1) {
		t.Fatalf("negative classColor wrap mismatch: %v vs %v", classColor(-1), classColor(len(detectionPalette)-1))
	}
	if classColor(3) != classColor(3+len(detectionPalette)) {
		t.Fatalf("classColor should repeat deterministically by palette length")
	}

	got := splitLabels([]byte("person\r\nbicycle \r\n car\n"))
	want := []string{"person", "bicycle", "car"}
	if !slices.Equal(got, want) {
		t.Fatalf("splitLabels = %#v, want %#v", got, want)
	}
	if empty := splitLabels(nil); empty != nil {
		t.Fatalf("splitLabels(nil) = %#v, want nil", empty)
	}
}

func countColorPixels(img *image.RGBA, target color.RGBA) int {
	b := img.Bounds()
	count := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			if img.RGBAAt(x, y) == target {
				count++
			}
		}
	}
	return count
}
