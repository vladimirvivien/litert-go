// Package vision provides standard-library image and raw video-frame
// preprocessing and postprocessing helpers for .tflite computer vision models.
package vision

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"slices"
)

// ResizeMode controls how source frames map onto target model input dimensions.
type ResizeMode int

const (
	// ResizeStretch stretches source images directly to Config.Width x Config.Height.
	ResizeStretch ResizeMode = iota
	// ResizeLetterbox preserves aspect ratio and pads remaining borders with PadColor.
	ResizeLetterbox
	// ResizeCenterCrop center-crops the source to match target aspect ratio before scaling.
	ResizeCenterCrop
)

// Interpolation selects the pixel resampling filter used by built-in resizing.
type Interpolation int

const (
	InterpBilinear Interpolation = iota
	InterpNearest
)

// ChannelOrder selects output RGB channel arrangement.
type ChannelOrder int

const (
	OrderRGB ChannelOrder = iota
	OrderBGR
)

// Scaler allows callers to plug in a custom high-quality image resizer without
// introducing extra dependencies on litert-go.
type Scaler interface {
	Scale(dst *image.RGBA, src image.Image)
}

// Config configures image and video-frame preprocessing.
// Mean and Std are indexed in the configured output ChannelOrder (R, G, B for
// OrderRGB; B, G, R for OrderBGR).
type Config struct {
	Width         int
	Height        int
	ResizeMode    ResizeMode
	Interpolation Interpolation
	ChannelOrder  ChannelOrder
	Mean          [3]float32
	Std           [3]float32
	PadColor      color.RGBA
	Scaler        Scaler
	// Grayscale outputs 1-channel Rec.601 luma instead of 3-channel RGB/BGR,
	// using Mean[0] and Std[0] for float32 normalization and ignoring ChannelOrder.
	Grayscale bool
}

// LetterboxInfo records source/destination geometry for mapping detection boxes
// back into normalized source-frame coordinates.
type LetterboxInfo struct {
	SrcWidth  int
	SrcHeight int
	DstWidth  int
	DstHeight int
	Scale     float32
	PadX      int
	PadY      int
}

// Decode decodes a PNG or JPEG image stream into an image.Image.
func Decode(r io.Reader) (image.Image, error) {
	if r == nil {
		return nil, fmt.Errorf("vision: nil reader")
	}
	img, _, err := image.Decode(r)
	if err != nil {
		return nil, fmt.Errorf("vision: decode image: %w", err)
	}
	return img, nil
}

// DecodeBytes decodes PNG or JPEG image bytes into an image.Image.
func DecodeBytes(data []byte) (image.Image, error) {
	if len(data) == 0 {
		return nil, fmt.Errorf("vision: empty image bytes")
	}
	return Decode(bytes.NewReader(data))
}

// FromRGB copies raw packed RGB24 video frame bytes into an *image.RGBA.
// If stride is zero, it defaults to width * 3.
func FromRGB(data []byte, width, height, stride int) (*image.RGBA, error) {
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("vision: invalid dimensions %dx%d", width, height)
	}
	if width > math.MaxInt/4 {
		return nil, fmt.Errorf("vision: dimensions %dx%d overflow buffer size", width, height)
	}
	minStride := width * 3
	if stride == 0 {
		stride = minStride
	}
	if stride < minStride {
		return nil, fmt.Errorf("vision: stride %d smaller than row bytes %d", stride, minStride)
	}
	if height-1 > (math.MaxInt-minStride)/stride || height > math.MaxInt/(width*4) {
		return nil, fmt.Errorf("vision: RGB buffer size overflows int for %dx%d stride=%d", width, height, stride)
	}
	need := (height-1)*stride + minStride
	if len(data) < need {
		return nil, fmt.Errorf("vision: RGB buffer length %d < required %d", len(data), need)
	}

	out := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		srcRow := data[y*stride:]
		dstRow := out.Pix[y*out.Stride:]
		for x := range width {
			si := x * 3
			di := x * 4
			dstRow[di] = srcRow[si]
			dstRow[di+1] = srcRow[si+1]
			dstRow[di+2] = srcRow[si+2]
			dstRow[di+3] = 255
		}
	}
	return out, nil
}

// FromRGBA copies raw packed RGBA32 video frame bytes into an *image.RGBA.
// If stride is zero, it defaults to width * 4.
func FromRGBA(data []byte, width, height, stride int) (*image.RGBA, error) {
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("vision: invalid dimensions %dx%d", width, height)
	}
	if width > math.MaxInt/4 {
		return nil, fmt.Errorf("vision: dimensions %dx%d overflow buffer size", width, height)
	}
	minStride := width * 4
	if stride == 0 {
		stride = minStride
	}
	if stride < minStride {
		return nil, fmt.Errorf("vision: stride %d smaller than row bytes %d", stride, minStride)
	}
	if height-1 > (math.MaxInt-minStride)/stride || height > math.MaxInt/minStride {
		return nil, fmt.Errorf("vision: RGBA buffer size overflows int for %dx%d stride=%d", width, height, stride)
	}
	need := (height-1)*stride + minStride
	if len(data) < need {
		return nil, fmt.Errorf("vision: RGBA buffer length %d < required %d", len(data), need)
	}

	out := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := range height {
		copy(out.Pix[y*out.Stride:y*out.Stride+minStride], data[y*stride:y*stride+minStride])
	}
	return out, nil
}

// FromYCbCr420 wraps copied YUV420 planar camera frame planes in an *image.YCbCr.
// If yStride or cStride is zero, packed widths are assumed.
func FromYCbCr420(y, cb, cr []byte, width, height, yStride, cStride int) (*image.YCbCr, error) {
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("vision: invalid dimensions %dx%d", width, height)
	}
	if yStride == 0 {
		yStride = width
	}
	cWidth := width/2 + width%2
	cHeight := height/2 + height%2
	if cStride == 0 {
		cStride = cWidth
	}
	if yStride < width || cStride < cWidth {
		return nil, fmt.Errorf("vision: invalid plane strides y=%d c=%d for %dx%d", yStride, cStride, width, height)
	}
	if height-1 > (math.MaxInt-width)/yStride || cHeight-1 > (math.MaxInt-cWidth)/cStride {
		return nil, fmt.Errorf("vision: YCbCr420 plane sizes overflow int for %dx%d", width, height)
	}
	needY := (height-1)*yStride + width
	needC := (cHeight-1)*cStride + cWidth
	if len(y) < needY || len(cb) < needC || len(cr) < needC {
		return nil, fmt.Errorf("vision: YCbCr420 plane sizes (%d,%d,%d) smaller than required (%d,%d,%d)",
			len(y), len(cb), len(cr), needY, needC, needC)
	}

	return &image.YCbCr{
		Y:              slices.Clone(y[:needY]),
		Cb:             slices.Clone(cb[:needC]),
		Cr:             slices.Clone(cr[:needC]),
		YStride:        yStride,
		CStride:        cStride,
		SubsampleRatio: image.YCbCrSubsampleRatio420,
		Rect:           image.Rect(0, 0, width, height),
	}, nil
}

// PreprocessFloat32 resizes img according to cfg and normalizes pixels into
// NHWC float32 order using (pixel - Mean[c]) / Std[c]. When Std is zero-valued,
// {255, 255, 255} is applied to scale bytes into [0, 1].
func PreprocessFloat32(img image.Image, cfg Config) ([]float32, LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	if _, stdErr := resolveFloat32Std(cfg); stdErr != nil {
		return nil, LetterboxInfo{}, stdErr
	}
	out := make([]float32, need)
	info, err := PreprocessFloat32Into(out, img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	return out, info, nil
}

func resolveFloat32Std(cfg Config) ([3]float32, error) {
	isBadMean := func(v float32) bool {
		return math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)
	}
	isBadStd := func(v float32) bool {
		return v == 0 || math.IsNaN(float64(v)) || math.IsInf(float64(v), 0)
	}
	var std [3]float32
	if cfg.Grayscale {
		if isBadMean(cfg.Mean[0]) {
			return [3]float32{}, fmt.Errorf("vision: Mean[0] must be finite for grayscale, got %v", cfg.Mean)
		}
		std0 := cfg.Std[0]
		if cfg.Std == ([3]float32{}) {
			std0 = 255
		} else if isBadStd(std0) {
			return [3]float32{}, fmt.Errorf("vision: Std[0] must be finite and non-zero for grayscale, got %v", cfg.Std)
		}
		std[0] = std0
		return std, nil
	}
	if isBadMean(cfg.Mean[0]) || isBadMean(cfg.Mean[1]) || isBadMean(cfg.Mean[2]) {
		return [3]float32{}, fmt.Errorf("vision: Mean channels must be finite, got %v", cfg.Mean)
	}
	std = cfg.Std
	if std == ([3]float32{}) {
		std = [3]float32{255, 255, 255}
	}
	if isBadStd(std[0]) || isBadStd(std[1]) || isBadStd(std[2]) {
		return [3]float32{}, fmt.Errorf("vision: Std channels must be finite and non-zero, got %v", cfg.Std)
	}
	return std, nil
}

// PreprocessFloat32Into resizes img according to cfg and writes normalized
// float32 pixels directly into dst without allocating the output slice.
func PreprocessFloat32Into(dst []float32, img image.Image, cfg Config) (LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}
	std, err := resolveFloat32Std(cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}
	if len(dst) < need {
		return LetterboxInfo{}, fmt.Errorf("vision: dst length %d < required %d", len(dst), need)
	}

	rgba, info, err := prepareCanvas(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}

	w := cfg.Width
	if cfg.Grayscale {
		inv0 := 1.0 / std[0]
		mean0 := cfg.Mean[0]
		for y := range cfg.Height {
			row := rgba.Pix[y*rgba.Stride:]
			dstIdx := y * w
			for x := range w {
				p := row[x*4 : x*4+4 : x*4+4]
				dst[dstIdx+x] = (float32(lumaByte(p[0], p[1], p[2])) - mean0) * inv0
			}
		}
		return info, nil
	}

	rOff, bOff := channelOffsets(cfg.ChannelOrder)
	inv0, inv1, inv2 := 1.0/std[0], 1.0/std[1], 1.0/std[2]
	mean0, mean1, mean2 := cfg.Mean[0], cfg.Mean[1], cfg.Mean[2]
	for y := range cfg.Height {
		row := rgba.Pix[y*rgba.Stride:]
		dstIdx := y * w * 3
		for x := range w {
			p := row[x*4 : x*4+4 : x*4+4]
			dst[dstIdx] = (float32(p[rOff]) - mean0) * inv0
			dst[dstIdx+1] = (float32(p[1]) - mean1) * inv1
			dst[dstIdx+2] = (float32(p[bOff]) - mean2) * inv2
			dstIdx += 3
		}
	}
	return info, nil
}

// PreprocessUint8 resizes img according to cfg into NHWC uint8 [0, 255] bytes.
func PreprocessUint8(img image.Image, cfg Config) ([]uint8, LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	out := make([]uint8, need)
	info, err := PreprocessUint8Into(out, img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	return out, info, nil
}

// PreprocessUint8Into resizes img according to cfg and writes NHWC uint8
// [0, 255] bytes directly into dst without allocating the output slice.
func PreprocessUint8Into(dst []uint8, img image.Image, cfg Config) (LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}
	if len(dst) < need {
		return LetterboxInfo{}, fmt.Errorf("vision: dst length %d < required %d", len(dst), need)
	}
	rgba, info, err := prepareCanvas(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}

	w := cfg.Width
	if cfg.Grayscale {
		for y := range cfg.Height {
			row := rgba.Pix[y*rgba.Stride:]
			dstIdx := y * w
			for x := range w {
				p := row[x*4 : x*4+4 : x*4+4]
				dst[dstIdx+x] = lumaByte(p[0], p[1], p[2])
			}
		}
		return info, nil
	}

	rOff, bOff := channelOffsets(cfg.ChannelOrder)
	for y := range cfg.Height {
		row := rgba.Pix[y*rgba.Stride:]
		dstIdx := y * w * 3
		for x := range w {
			p := row[x*4 : x*4+4 : x*4+4]
			dst[dstIdx] = p[rOff]
			dst[dstIdx+1] = p[1]
			dst[dstIdx+2] = p[bOff]
			dstIdx += 3
		}
	}
	return info, nil
}

// PreprocessInt8 resizes img according to cfg into NHWC signed int8 [-128, 127]
// bytes by centering each uint8 channel around 128.
func PreprocessInt8(img image.Image, cfg Config) ([]int8, LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	out := make([]int8, need)
	info, err := PreprocessInt8Into(out, img, cfg)
	if err != nil {
		return nil, LetterboxInfo{}, err
	}
	return out, info, nil
}

// PreprocessInt8Into resizes img according to cfg and writes NHWC signed int8
// [-128, 127] bytes directly into dst without allocating the output slice.
func PreprocessInt8Into(dst []int8, img image.Image, cfg Config) (LetterboxInfo, error) {
	need, err := validatePreprocessTarget(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}
	if len(dst) < need {
		return LetterboxInfo{}, fmt.Errorf("vision: dst length %d < required %d", len(dst), need)
	}
	rgba, info, err := prepareCanvas(img, cfg)
	if err != nil {
		return LetterboxInfo{}, err
	}

	w := cfg.Width
	if cfg.Grayscale {
		for y := range cfg.Height {
			row := rgba.Pix[y*rgba.Stride:]
			dstIdx := y * w
			for x := range w {
				p := row[x*4 : x*4+4 : x*4+4]
				dst[dstIdx+x] = int8(int(lumaByte(p[0], p[1], p[2])) - 128)
			}
		}
		return info, nil
	}

	rOff, bOff := channelOffsets(cfg.ChannelOrder)
	for y := range cfg.Height {
		row := rgba.Pix[y*rgba.Stride:]
		dstIdx := y * w * 3
		for x := range w {
			p := row[x*4 : x*4+4 : x*4+4]
			dst[dstIdx] = int8(int(p[rOff]) - 128)
			dst[dstIdx+1] = int8(int(p[1]) - 128)
			dst[dstIdx+2] = int8(int(p[bOff]) - 128)
			dstIdx += 3
		}
	}
	return info, nil
}

func validatePreprocessTarget(img image.Image, cfg Config) (int, error) {
	if img == nil {
		return 0, fmt.Errorf("vision: nil image")
	}
	if cfg.Width <= 0 || cfg.Height <= 0 {
		return 0, fmt.Errorf("vision: invalid target dimensions %dx%d", cfg.Width, cfg.Height)
	}
	switch cfg.ResizeMode {
	case ResizeStretch, ResizeLetterbox, ResizeCenterCrop:
	default:
		return 0, fmt.Errorf("vision: unknown ResizeMode %d", cfg.ResizeMode)
	}
	switch cfg.Interpolation {
	case InterpBilinear, InterpNearest:
	default:
		return 0, fmt.Errorf("vision: unknown Interpolation %d", cfg.Interpolation)
	}
	switch cfg.ChannelOrder {
	case OrderRGB, OrderBGR:
	default:
		return 0, fmt.Errorf("vision: unknown ChannelOrder %d", cfg.ChannelOrder)
	}
	ch := 3
	if cfg.Grayscale {
		ch = 1
	}
	if cfg.Width > math.MaxInt/4 || cfg.Height > math.MaxInt/(cfg.Width*4) {
		return 0, fmt.Errorf("vision: target dimensions %dx%d overflow buffer size", cfg.Width, cfg.Height)
	}
	return cfg.Width * cfg.Height * ch, nil
}

func lumaByte(r, g, b uint8) uint8 {
	return uint8((299*uint32(r) + 587*uint32(g) + 114*uint32(b) + 500) / 1000)
}

func channelOffsets(order ChannelOrder) (rOff, bOff int) {
	if order == OrderBGR {
		return 2, 0
	}
	return 0, 2
}

func prepareCanvas(img image.Image, cfg Config) (*image.RGBA, LetterboxInfo, error) {
	if img == nil {
		return nil, LetterboxInfo{}, fmt.Errorf("vision: nil image")
	}
	if cfg.Width <= 0 || cfg.Height <= 0 {
		return nil, LetterboxInfo{}, fmt.Errorf("vision: invalid target dimensions %dx%d", cfg.Width, cfg.Height)
	}
	bounds := img.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil, LetterboxInfo{}, fmt.Errorf("vision: empty source image bounds %v", bounds)
	}

	info := LetterboxInfo{
		SrcWidth:  srcW,
		SrcHeight: srcH,
		DstWidth:  cfg.Width,
		DstHeight: cfg.Height,
		Scale:     1,
	}

	srcRGBA := ensureRGBA(img, bounds)
	if cfg.ResizeMode == ResizeStretch && cfg.Scaler == nil && srcW == cfg.Width && srcH == cfg.Height {
		return srcRGBA, info, nil
	}
	dst := image.NewRGBA(image.Rect(0, 0, cfg.Width, cfg.Height))

	switch cfg.ResizeMode {
	case ResizeStretch:
		scaleInto(dst, srcRGBA, cfg.Interpolation, cfg.Scaler)
		return dst, info, nil

	case ResizeLetterbox:
		fillRGBA(dst, cfg.PadColor)
		scale := min(float64(cfg.Width)/float64(srcW), float64(cfg.Height)/float64(srcH))
		scaledW := max(1, min(cfg.Width, int(math.Round(float64(srcW)*scale))))
		scaledH := max(1, min(cfg.Height, int(math.Round(float64(srcH)*scale))))
		padX := (cfg.Width - scaledW) / 2
		padY := (cfg.Height - scaledH) / 2

		sub := dst.SubImage(image.Rect(padX, padY, padX+scaledW, padY+scaledH)).(*image.RGBA)
		normalized := &image.RGBA{
			Pix:    sub.Pix,
			Stride: sub.Stride,
			Rect:   image.Rect(0, 0, scaledW, scaledH),
		}
		scaleInto(normalized, srcRGBA, cfg.Interpolation, cfg.Scaler)

		info.Scale = float32(scale)
		info.PadX = padX
		info.PadY = padY
		return dst, info, nil

	case ResizeCenterCrop:
		targetAspect := float64(cfg.Width) / float64(cfg.Height)
		srcAspect := float64(srcW) / float64(srcH)
		cropX, cropY, cropW, cropH := 0, 0, srcW, srcH
		if srcAspect > targetAspect {
			cropW = min(srcW, max(1, int(math.Round(float64(srcH)*targetAspect))))
			cropX = (srcW - cropW) / 2
		} else if srcAspect < targetAspect {
			cropH = min(srcH, max(1, int(math.Round(float64(srcW)/targetAspect))))
			cropY = (srcH - cropH) / 2
		}
		cropped := &image.RGBA{
			Pix:    srcRGBA.Pix[cropY*srcRGBA.Stride+cropX*4:],
			Stride: srcRGBA.Stride,
			Rect:   image.Rect(0, 0, cropW, cropH),
		}
		scaleInto(dst, cropped, cfg.Interpolation, cfg.Scaler)
		info.Scale = float32(cfg.Width) / float32(cropW)
		return dst, info, nil

	default:
		return nil, LetterboxInfo{}, fmt.Errorf("vision: unknown ResizeMode %d", cfg.ResizeMode)
	}
}

func ensureRGBA(img image.Image, bounds image.Rectangle) *image.RGBA {
	if r, ok := img.(*image.RGBA); ok && bounds.Min == (image.Point{}) {
		return r
	}
	rgba := image.NewRGBA(image.Rect(0, 0, bounds.Dx(), bounds.Dy()))
	draw.Draw(rgba, rgba.Bounds(), img, bounds.Min, draw.Src)
	return rgba
}

func fillRGBA(dst *image.RGBA, c color.RGBA) {
	if c == (color.RGBA{}) {
		return
	}
	w, h := dst.Rect.Dx(), dst.Rect.Dy()
	if w <= 0 || h <= 0 {
		return
	}
	rowBytes := w * 4
	firstRow := dst.Pix[:rowBytes:rowBytes]
	for x := range w {
		p := firstRow[x*4 : x*4+4 : x*4+4]
		p[0] = c.R
		p[1] = c.G
		p[2] = c.B
		p[3] = c.A
	}
	for y := 1; y < h; y++ {
		copy(dst.Pix[y*dst.Stride:y*dst.Stride+rowBytes], firstRow)
	}
}

type interpTap struct {
	i0, i1 int
	w0, w1 float64
}

func scaleInto(dst, src *image.RGBA, interp Interpolation, scaler Scaler) {
	if scaler != nil {
		scaler.Scale(dst, src)
		return
	}
	dstW, dstH := dst.Rect.Dx(), dst.Rect.Dy()
	srcW, srcH := src.Rect.Dx(), src.Rect.Dy()

	if interp == InterpNearest {
		for y := range dstH {
			sy := (y * srcH) / dstH
			srcRow := src.Pix[sy*src.Stride:]
			dstRow := dst.Pix[y*dst.Stride:]
			for x := range dstW {
				sx := (x * srcW) / dstW
				copy(dstRow[x*4:x*4+4], srcRow[sx*4:sx*4+4])
			}
		}
		return
	}

	xRatio := float64(srcW) / float64(dstW)
	yRatio := float64(srcH) / float64(dstH)
	xTaps := make([]interpTap, dstW)
	for x := range dstW {
		fx := (float64(x)+0.5)*xRatio - 0.5
		if fx < 0 {
			fx = 0
		}
		x0 := int(fx)
		wx := fx - float64(x0)
		x1 := min(x0+1, srcW-1)
		x0 = min(x0, srcW-1)
		xTaps[x] = interpTap{
			i0: x0 * 4,
			i1: x1 * 4,
			w0: 1.0 - wx,
			w1: wx,
		}
	}

	for y := range dstH {
		fy := (float64(y)+0.5)*yRatio - 0.5
		if fy < 0 {
			fy = 0
		}
		y0 := int(fy)
		wy := fy - float64(y0)
		y1 := min(y0+1, srcH-1)
		y0 = min(y0, srcH-1)

		row0 := src.Pix[y0*src.Stride:]
		row1 := src.Pix[y1*src.Stride:]
		dstRow := dst.Pix[y*dst.Stride:]
		iy0 := 1.0 - wy

		for x, xt := range xTaps {
			w00 := xt.w0 * iy0
			w10 := xt.w1 * iy0
			w01 := xt.w0 * wy
			w11 := xt.w1 * wy

			p00 := row0[xt.i0 : xt.i0+4 : xt.i0+4]
			p10 := row0[xt.i1 : xt.i1+4 : xt.i1+4]
			p01 := row1[xt.i0 : xt.i0+4 : xt.i0+4]
			p11 := row1[xt.i1 : xt.i1+4 : xt.i1+4]

			dx := x * 4
			d := dstRow[dx : dx+3 : dx+3]
			d[0] = uint8(float64(p00[0])*w00 + float64(p10[0])*w10 + float64(p01[0])*w01 + float64(p11[0])*w11 + 0.5)
			d[1] = uint8(float64(p00[1])*w00 + float64(p10[1])*w10 + float64(p01[1])*w01 + float64(p11[1])*w11 + 0.5)
			d[2] = uint8(float64(p00[2])*w00 + float64(p10[2])*w10 + float64(p01[2])*w01 + float64(p11[2])*w11 + 0.5)
		}
	}
}
