package vision_test

import (
	"bytes"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"math"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func makeCheckerboard(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			if (x < w/2) != (y < h/2) {
				img.SetRGBA(x, y, color.RGBA{R: 255, G: 0, B: 0, A: 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 255, A: 255})
			}
		}
	}
	return img
}

type mockScaler struct {
	called bool
}

func (m *mockScaler) Scale(dst *image.RGBA, src image.Image) {
	m.called = true
	b := dst.Rect
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			dst.SetRGBA(x, y, color.RGBA{R: 42, G: 84, B: 126, A: 255})
		}
	}
}

func TestDecodePNGAndJPEG(t *testing.T) {
	src := makeCheckerboard(16, 12)

	var pngBuf bytes.Buffer
	if err := png.Encode(&pngBuf, src); err != nil {
		t.Fatal(err)
	}
	imgPNG, err := vision.DecodeBytes(pngBuf.Bytes())
	if err != nil {
		t.Fatalf("DecodeBytes PNG: %v", err)
	}
	if imgPNG.Bounds().Dx() != 16 || imgPNG.Bounds().Dy() != 12 {
		t.Fatalf("unexpected PNG bounds: %v", imgPNG.Bounds())
	}

	var jpgBuf bytes.Buffer
	if encodeErr := jpeg.Encode(&jpgBuf, src, nil); encodeErr != nil {
		t.Fatal(encodeErr)
	}
	imgJPG, err := vision.Decode(&jpgBuf)
	if err != nil {
		t.Fatalf("Decode JPEG: %v", err)
	}
	if imgJPG.Bounds().Dx() != 16 || imgJPG.Bounds().Dy() != 12 {
		t.Fatalf("unexpected JPEG bounds: %v", imgJPG.Bounds())
	}
}

func TestRawVideoAdapters(t *testing.T) {
	rgb := []byte{
		255, 10, 20, 30, 40, 50,
		60, 70, 80, 90, 100, 110,
	}
	imgRGB, err := vision.FromRGB(rgb, 2, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := imgRGB.RGBAAt(1, 0); got != (color.RGBA{R: 30, G: 40, B: 50, A: 255}) {
		t.Fatalf("FromRGB(1,0) = %+v", got)
	}

	rgba := make([]byte, 2*12) // stride 12 for width 2
	rgba[0], rgba[1], rgba[2], rgba[3] = 11, 22, 33, 255
	rgba[12], rgba[13], rgba[14], rgba[15] = 44, 55, 66, 255
	imgRGBA, err := vision.FromRGBA(rgba, 2, 2, 12)
	if err != nil {
		t.Fatal(err)
	}
	if got := imgRGBA.RGBAAt(0, 1); got != (color.RGBA{R: 44, G: 55, B: 66, A: 255}) {
		t.Fatalf("FromRGBA(0,1) = %+v", got)
	}

	y := []byte{16, 16, 16, 16, 200, 200, 200, 200}
	cb := []byte{128, 128}
	cr := []byte{128, 128}
	imgYUV, err := vision.FromYCbCr420(y, cb, cr, 4, 2, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	if imgYUV.Bounds().Dx() != 4 || imgYUV.Bounds().Dy() != 2 {
		t.Fatalf("unexpected YUV bounds: %v", imgYUV.Bounds())
	}

	if _, badErr := vision.FromRGB(rgb[:2], 2, 2, 0); badErr == nil {
		t.Fatal("expected short buffer error")
	}
}

func TestPreprocessModesOrdersAndDtypes(t *testing.T) {
	// 4x2 horizontal red bar on top, blue bar on bottom? Make uniform orange for normalization check.
	uniform := image.NewRGBA(image.Rect(0, 0, 8, 4))
	for y := range 4 {
		for x := range 8 {
			uniform.SetRGBA(x, y, color.RGBA{R: 255, G: 128, B: 0, A: 255})
		}
	}

	// Default float32 [0, 1] RGB normalization.
	f32, _, err := vision.PreprocessFloat32(uniform, vision.Config{
		Width:  4,
		Height: 4,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(f32) != 4*4*3 {
		t.Fatalf("len = %d, want 48", len(f32))
	}
	if math.Abs(float64(f32[0]-1.0)) > 1e-5 || math.Abs(float64(f32[1]-128.0/255.0)) > 1e-3 || f32[2] != 0 {
		t.Fatalf("unexpected default normalized pixel: %v", f32[:3])
	}

	// BGR uint8 + Nearest + CenterCrop.
	u8, _, err := vision.PreprocessUint8(uniform, vision.Config{
		Width:         2,
		Height:        2,
		ResizeMode:    vision.ResizeCenterCrop,
		Interpolation: vision.InterpNearest,
		ChannelOrder:  vision.OrderBGR,
	})
	if err != nil {
		t.Fatal(err)
	}
	if u8[0] != 0 || u8[1] != 128 || u8[2] != 255 {
		t.Fatalf("unexpected BGR pixel: %v", u8[:3])
	}

	// Signed int8 centering (-128..127).
	i8, _, err := vision.PreprocessInt8(uniform, vision.Config{Width: 2, Height: 2})
	if err != nil {
		t.Fatal(err)
	}
	if i8[0] != 127 || i8[1] != 0 || i8[2] != -128 {
		t.Fatalf("unexpected int8 pixel: %v", i8[:3])
	}

	// Custom Scaler hook.
	ms := &mockScaler{}
	u8Scaled, _, err := vision.PreprocessUint8(uniform, vision.Config{
		Width:  4,
		Height: 4,
		Scaler: ms,
	})
	if err != nil || !ms.called {
		t.Fatalf("custom Scaler failed: called=%v err=%v", ms.called, err)
	}
	if u8Scaled[0] != 42 || u8Scaled[1] != 84 || u8Scaled[2] != 126 {
		t.Fatalf("unexpected Scaler output: %v", u8Scaled[:3])
	}

	// Letterbox padding and UnletterboxBox round-trip.
	wide := image.NewRGBA(image.Rect(0, 0, 400, 200))
	for y := range 200 {
		for x := range 400 {
			wide.SetRGBA(x, y, color.RGBA{R: 200, G: 100, B: 50, A: 255})
		}
	}
	lbU8, info, err := vision.PreprocessUint8(wide, vision.Config{
		Width:      200,
		Height:     200,
		ResizeMode: vision.ResizeLetterbox,
		PadColor:   color.RGBA{R: 114, G: 114, B: 114, A: 255},
	})
	if err != nil {
		t.Fatal(err)
	}
	if info.PadX != 0 || info.PadY != 50 || math.Abs(float64(info.Scale-0.5)) > 1e-6 {
		t.Fatalf("unexpected LetterboxInfo: %+v", info)
	}
	// Row 0 is top letterbox padding (114, 114, 114).
	if lbU8[0] != 114 || lbU8[1] != 114 || lbU8[2] != 114 {
		t.Fatalf("expected pad color at top border, got %v", lbU8[:3])
	}

	unboxed := vision.UnletterboxBox(tensor.Box{YMin: 0.25, XMin: 0, YMax: 0.75, XMax: 1}, info)
	if math.Abs(float64(unboxed.YMin)) > 1e-4 || math.Abs(float64(unboxed.YMax-1.0)) > 1e-4 {
		t.Fatalf("UnletterboxBox = %+v, want [0,0,1,1]", unboxed)
	}
}

func TestPostprocessHelpers(t *testing.T) {
	cls := vision.ClassifyTopK([]float32{0.1, 0.7, 0.2}, []string{"bg", "cat"}, 3)
	if len(cls) != 3 || cls[0].Label != "cat" || cls[1].Label != "class_2" {
		t.Fatalf("ClassifyTopK = %+v", cls)
	}

	dets, err := vision.DecodeDetections(
		[]float32{0.1, 0.1, 0.5, 0.5, 0.2, 0.2, 0.8, 0.8},
		[]float32{1, 3},
		[]float32{0.9, 0.3},
		2,
		0.5,
	)
	if err != nil || len(dets) != 1 || dets[0].ClassID != 1 {
		t.Fatalf("DecodeDetections = %+v, %v", dets, err)
	}

	mask, err := vision.ArgmaxMask([]float32{
		0.1, 0.9, 0.0,
		0.8, 0.2, 0.0,
		0.0, 0.1, 0.9,
		0.2, 0.5, 0.3,
	}, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	wantMask := []uint8{1, 0, 2, 1}
	for i := range wantMask {
		if mask[i] != wantMask[i] {
			t.Fatalf("mask = %v, want %v", mask, wantMask)
		}
	}
}

func TestPreprocessBilinearGradientAndSameSizeFastPath(t *testing.T) {
	// Horizontal red gradient across 8x4 -> bilinear downscale 4x2 (both RGB & BGR).
	src := image.NewRGBA(image.Rect(0, 0, 8, 4))
	for y := range 4 {
		for x := range 8 {
			src.SetRGBA(x, y, color.RGBA{
				R: uint8(x * 32),
				G: uint8(y * 60),
				B: uint8(255 - x*32),
				A: 255,
			})
		}
	}

	u8, _, err := vision.PreprocessUint8(src, vision.Config{
		Width:        4,
		Height:       2,
		ResizeMode:   vision.ResizeStretch,
		ChannelOrder: vision.OrderRGB,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Row 0 interpolates vertically near y=0.5 (G ~ 30), moving left->right increases R and decreases B smoothly.
	for x := range 3 {
		curR := u8[x*3]
		nextR := u8[(x+1)*3]
		curB := u8[x*3+2]
		nextB := u8[(x+1)*3+2]
		if curR >= nextR || curB <= nextB {
			t.Fatalf("expected smooth bilinear gradient at col %d: cur=(%d,%d) next=(%d,%d)", x, curR, curB, nextR, nextB)
		}
	}
	if u8[1] < 20 || u8[1] > 40 {
		t.Fatalf("unexpected row-0 interpolated G=%d", u8[1])
	}

	// Same-size fast path (8x4 -> 8x4) must preserve exact pixel values in BGR too.
	bgr, _, err := vision.PreprocessUint8(src, vision.Config{
		Width:        8,
		Height:       4,
		ResizeMode:   vision.ResizeStretch,
		ChannelOrder: vision.OrderBGR,
	})
	if err != nil {
		t.Fatal(err)
	}
	idx := (2*8 + 3) * 3
	want := src.RGBAAt(3, 2)
	if bgr[idx] != want.B || bgr[idx+1] != want.G || bgr[idx+2] != want.R {
		t.Fatalf("same-size BGR pixel(3,2) = %v, want (%d,%d,%d)", bgr[idx:idx+3], want.B, want.G, want.R)
	}
}

func BenchmarkPreprocessFloat32(b *testing.B) {
	src := makeCheckerboard(640, 480)
	cfg := vision.Config{
		Width:         224,
		Height:        224,
		ResizeMode:    vision.ResizeStretch,
		Interpolation: vision.InterpBilinear,
		ChannelOrder:  vision.OrderRGB,
	}
	b.ReportAllocs()
	for b.Loop() {
		out, _, err := vision.PreprocessFloat32(src, cfg)
		if err != nil || len(out) != 224*224*3 {
			b.Fatalf("PreprocessFloat32 failed: len=%d err=%v", len(out), err)
		}
	}
}

type nonSubImage struct {
	inner image.Image
}

func (n nonSubImage) ColorModel() color.Model { return n.inner.ColorModel() }
func (n nonSubImage) Bounds() image.Rectangle { return n.inner.Bounds() }
func (n nonSubImage) At(x, y int) color.Color { return n.inner.At(x, y) }

func TestPreprocessIntoVariants(t *testing.T) {
	src := makeCheckerboard(12, 8)
	cfgs := []vision.Config{
		{Width: 6, Height: 6, ResizeMode: vision.ResizeStretch},
		{Width: 6, Height: 6, ResizeMode: vision.ResizeLetterbox, ChannelOrder: vision.OrderBGR, PadColor: color.RGBA{R: 114, G: 114, B: 114, A: 255}},
		{Width: 4, Height: 4, ResizeMode: vision.ResizeCenterCrop, Grayscale: true},
	}

	for _, cfg := range cfgs {
		ch := 3
		if cfg.Grayscale {
			ch = 1
		}
		need := cfg.Width * cfg.Height * ch

		wantF, wantInfoF, err := vision.PreprocessFloat32(src, cfg)
		if err != nil {
			t.Fatal(err)
		}
		dstF := make([]float32, need+3)
		dstF[need], dstF[need+1], dstF[need+2] = 9, 8, 7
		gotInfoF, err := vision.PreprocessFloat32Into(dstF, src, cfg)
		if err != nil || gotInfoF != wantInfoF || !slices.Equal(dstF[:need], wantF) {
			t.Fatalf("PreprocessFloat32Into mismatch: info=%+v/%+v err=%v", gotInfoF, wantInfoF, err)
		}
		if dstF[need] != 9 || dstF[need+1] != 8 || dstF[need+2] != 7 {
			t.Fatalf("PreprocessFloat32Into touched sentinel tail: %v", dstF[need:])
		}

		wantU, wantInfoU, err := vision.PreprocessUint8(src, cfg)
		if err != nil {
			t.Fatal(err)
		}
		dstU := make([]uint8, need+2)
		dstU[need], dstU[need+1] = 200, 201
		gotInfoU, err := vision.PreprocessUint8Into(dstU, src, cfg)
		if err != nil || gotInfoU != wantInfoU || !slices.Equal(dstU[:need], wantU) {
			t.Fatalf("PreprocessUint8Into mismatch: info=%+v/%+v err=%v", gotInfoU, wantInfoU, err)
		}
		if dstU[need] != 200 || dstU[need+1] != 201 {
			t.Fatalf("PreprocessUint8Into touched sentinel tail: %v", dstU[need:])
		}

		wantI, wantInfoI, err := vision.PreprocessInt8(src, cfg)
		if err != nil {
			t.Fatal(err)
		}
		dstI := make([]int8, need+2)
		dstI[need], dstI[need+1] = 42, -42
		gotInfoI, err := vision.PreprocessInt8Into(dstI, src, cfg)
		if err != nil || gotInfoI != wantInfoI || !slices.Equal(dstI[:need], wantI) {
			t.Fatalf("PreprocessInt8Into mismatch: info=%+v/%+v err=%v", gotInfoI, wantInfoI, err)
		}
		if dstI[need] != 42 || dstI[need+1] != -42 {
			t.Fatalf("PreprocessInt8Into touched sentinel tail: %v", dstI[need:])
		}
	}

	// Short destinations and invalid arguments.
	validCfg := vision.Config{Width: 4, Height: 4}
	if _, err := vision.PreprocessFloat32Into(make([]float32, 4*4*3-1), src, validCfg); err == nil {
		t.Fatal("expected short float32 dst error")
	}
	if _, err := vision.PreprocessUint8Into(make([]uint8, 4*4*3-1), src, validCfg); err == nil {
		t.Fatal("expected short uint8 dst error")
	}
	if _, err := vision.PreprocessInt8Into(make([]int8, 4*4*3-1), src, validCfg); err == nil {
		t.Fatal("expected short int8 dst error")
	}
	if _, err := vision.PreprocessUint8Into(make([]uint8, 16), nil, validCfg); err == nil {
		t.Fatal("expected nil image error")
	}
	if _, _, err := vision.PreprocessUint8(src, vision.Config{Width: 0, Height: 4}); err == nil {
		t.Fatal("expected invalid target dimensions error")
	}
}

func TestPreprocessGrayscale(t *testing.T) {
	// 5x1 strip: Red, Green, Blue, White, Black
	img := image.NewRGBA(image.Rect(0, 0, 5, 1))
	img.SetRGBA(0, 0, color.RGBA{R: 255, G: 0, B: 0, A: 255})
	img.SetRGBA(1, 0, color.RGBA{R: 0, G: 255, B: 0, A: 255})
	img.SetRGBA(2, 0, color.RGBA{R: 0, G: 0, B: 255, A: 255})
	img.SetRGBA(3, 0, color.RGBA{R: 255, G: 255, B: 255, A: 255})
	img.SetRGBA(4, 0, color.RGBA{R: 0, G: 0, B: 0, A: 255})

	// Rec.601 luma: (299*r + 587*g + 114*b + 500) / 1000 -> [76, 150, 29, 255, 0]
	wantU8 := []uint8{76, 150, 29, 255, 0}

	u8RGB, _, err := vision.PreprocessUint8(img, vision.Config{Width: 5, Height: 1, Grayscale: true, ChannelOrder: vision.OrderRGB})
	if err != nil || !slices.Equal(u8RGB, wantU8) {
		t.Fatalf("Grayscale RGB uint8 = %v, want %v (err=%v)", u8RGB, wantU8, err)
	}
	// ChannelOrder must be ignored in Grayscale mode.
	u8BGR, _, err := vision.PreprocessUint8(img, vision.Config{Width: 5, Height: 1, Grayscale: true, ChannelOrder: vision.OrderBGR})
	if err != nil || !slices.Equal(u8BGR, wantU8) {
		t.Fatalf("Grayscale BGR uint8 = %v, want %v (err=%v)", u8BGR, wantU8, err)
	}

	// Signed int8 centering around 128.
	i8, _, err := vision.PreprocessInt8(img, vision.Config{Width: 5, Height: 1, Grayscale: true})
	wantI8 := []int8{-52, 22, -99, 127, -128}
	if err != nil || !slices.Equal(i8, wantI8) {
		t.Fatalf("Grayscale int8 = %v, want %v (err=%v)", i8, wantI8, err)
	}

	// Custom Mean[0] / Std[0] normalization.
	f32, _, err := vision.PreprocessFloat32(img, vision.Config{
		Width:     5,
		Height:    1,
		Grayscale: true,
		Mean:      [3]float32{127.5},
		Std:       [3]float32{127.5},
	})
	if err != nil || len(f32) != 5 {
		t.Fatalf("Grayscale float32 failed: len=%d err=%v", len(f32), err)
	}
	if math.Abs(float64(f32[3]-1.0)) > 1e-5 || math.Abs(float64(f32[4]+1.0)) > 1e-5 {
		t.Fatalf("Grayscale normalized extremes = (%v, %v), want (1, -1)", f32[3], f32[4])
	}

	// Zero Std[0] when Std is non-zero overall must fail in grayscale mode.
	if _, _, badErr := vision.PreprocessFloat32(img, vision.Config{
		Width:     5,
		Height:    1,
		Grayscale: true,
		Std:       [3]float32{0, 1, 1},
	}); badErr == nil {
		t.Fatal("expected error for Std[0] == 0 in grayscale mode")
	}
}

func TestCropBox(t *testing.T) {
	// 100x80 image offset from (10, 20) to verify non-zero Bounds().Min handling.
	src := image.NewRGBA(image.Rect(10, 20, 110, 100))
	for y := 20; y < 100; y++ {
		for x := 10; x < 110; x++ {
			c := color.RGBA{R: 10, G: 20, B: 30, A: 255}
			if x >= 60 && y >= 60 {
				c = color.RGBA{R: 200, G: 150, B: 100, A: 255}
			}
			src.SetRGBA(x, y, c)
		}
	}

	// Fast SubImage path on bottom-right quadrant ([0.5, 0.5, 1.0, 1.0]).
	qSub := vision.CropBox(src, tensor.Box{YMin: 0.5, XMin: 0.5, YMax: 1.0, XMax: 1.0})
	if qSub == nil || qSub.Bounds().Dx() != 50 || qSub.Bounds().Dy() != 40 {
		t.Fatalf("CropBox fast path bounds = %v, want 50x40", qSub)
	}
	u8, _, err := vision.PreprocessUint8(qSub, vision.Config{Width: 2, Height: 2, Interpolation: vision.InterpNearest})
	if err != nil {
		t.Fatal(err)
	}
	if u8[0] != 200 || u8[1] != 150 || u8[2] != 100 {
		t.Fatalf("cropped quadrant pixels = %v, want [200 150 100]", u8[:3])
	}

	// Fallback copy path (no SubImage method) and out-of-range clamping.
	qCopy := vision.CropBox(nonSubImage{inner: src}, tensor.Box{YMin: 0.4, XMin: 0.4, YMax: 2.0, XMax: 2.0})
	if qCopy == nil || qCopy.Bounds().Dx() != 60 || qCopy.Bounds().Dy() != 48 {
		t.Fatalf("CropBox fallback bounds = %v, want 60x48", qCopy)
	}

	// Degenerate / invalid cases return nil without panicking.
	if got := vision.CropBox(nil, tensor.Box{YMin: 0, XMin: 0, YMax: 1, XMax: 1}); got != nil {
		t.Fatalf("expected nil for nil image, got %v", got)
	}
	if got := vision.CropBox(image.NewRGBA(image.Rectangle{}), tensor.Box{YMin: 0, XMin: 0, YMax: 1, XMax: 1}); got != nil {
		t.Fatalf("expected nil for empty bounds image, got %v", got)
	}
	if got := vision.CropBox(src, tensor.Box{YMin: 0.5, XMin: 0.8, YMax: 0.9, XMax: 0.2}); got != nil {
		t.Fatalf("expected nil for inverted box, got %v", got)
	}
	if got := vision.CropBox(src, tensor.Box{YMin: 0.5, XMin: 0.5, YMax: 0.5, XMax: 0.9}); got != nil {
		t.Fatalf("expected nil for zero-height box, got %v", got)
	}
	if got := vision.CropBox(src, tensor.Box{YMin: float32(math.NaN()), XMin: 0, YMax: 1, XMax: 1}); got != nil {
		t.Fatalf("expected nil for NaN box, got %v", got)
	}
}
