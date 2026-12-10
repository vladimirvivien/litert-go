// Command video-frames demonstrates streaming raw RGB video frames through a
// pre-allocated litert.Runner for zero-allocation execution.
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"os"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// main executes the video-frames CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "video-frames: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, opens a 4D NHWC vision model, allocates a reusable
// Runner plus scratch RGB/RGBA frame buffers, and streams synthetic frames
// through writePreprocessed, runner.Run, and ReadSliceInto to report FPS.
func run() error {
	modelPath := flag.String("model", "", "path to 4D NHWC vision .tflite model")
	srcWidth := flag.Int("width", 640, "raw video frame width")
	srcHeight := flag.Int("height", 480, "raw video frame height")
	numFrames := flag.Int("frames", 30, "number of synthetic frames to process")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *srcWidth <= 0 || *srcHeight <= 0 || *numFrames <= 0 {
		return fmt.Errorf("usage: video-frames -model mobilenet.tflite [-width 640 -height 480 -frames 30]")
	}

	ctx := context.Background()
	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
	}

	eng, err := litert.Open(ctx, *modelPath,
		litert.WithLibDir(dir),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	sig := eng.DefaultSignature()
	if sig == nil || len(sig.Inputs()) == 0 || len(sig.Outputs()) == 0 {
		return fmt.Errorf("model signature missing inputs or outputs")
	}
	inSpec := sig.Inputs()[0]
	if len(inSpec.Type.Shape) < 4 {
		return fmt.Errorf("expected NHWC 4D input shape, got %v", inSpec.Type.Shape)
	}

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	cfg := vision.Config{
		Width:         int(inSpec.Type.Shape[2]),
		Height:        int(inSpec.Type.Shape[1]),
		Interpolation: vision.InterpBilinear,
	}

	rawFrame := make([]byte, (*srcWidth)*(*srcHeight)*3)
	rgba := image.NewRGBA(image.Rect(0, 0, *srcWidth, *srcHeight))
	outSpec := sig.Outputs()[0]
	var outFloat []float32
	if outSpec.Type.ElementType == litert.ElementFloat32 {
		outElems, ok := outSpec.Type.NumElements()
		if !ok {
			return fmt.Errorf("output %q has dynamic shape %v", outSpec.Name, outSpec.Type.Shape)
		}
		outFloat = make([]float32, outElems)
	}

	start := time.Now()
	for frameIdx := range *numFrames {
		fillGradient(rawFrame, *srcWidth, *srcHeight, frameIdx)
		copyRGBToRGBA(rgba, rawFrame, *srcWidth, *srcHeight)

		if wErr := writePreprocessed(runner.Input(0), rgba, cfg, inSpec.Type.ElementType); wErr != nil {
			return fmt.Errorf("write frame %d: %w", frameIdx, wErr)
		}
		if rErr := runner.Run(ctx); rErr != nil {
			return fmt.Errorf("run frame %d: %w", frameIdx, rErr)
		}
		if outSpec.Type.ElementType == litert.ElementFloat32 {
			if rdErr := runner.Output(0).ReadSliceInto(outFloat); rdErr != nil {
				return rdErr
			}
		}
	}
	elapsed := time.Since(start)
	fps := 0.0
	if elapsed > 0 {
		fps = float64(*numFrames) / elapsed.Seconds()
	}
	fmt.Printf("Processed %d frames in %v (%.1f FPS)\n", *numFrames, elapsed.Round(time.Millisecond), fps)
	return nil
}

// fillGradient writes a synthetic animated RGB24 test pattern for frame tick
// into rgb (packed w x h x 3 bytes).
func fillGradient(rgb []byte, w, h, tick int) {
	offset := byte(tick * 7)
	for y := range h {
		row := rgb[y*w*3:]
		for x := range w {
			off := x * 3
			row[off] = byte(x) + offset
			row[off+1] = byte(y)
			row[off+2] = 128
		}
	}
}

// copyRGBToRGBA unpacks tightly packed 24-bit RGB bytes into a reused
// *image.RGBA canvas with opaque alpha (255) to avoid per-frame allocations.
func copyRGBToRGBA(dst *image.RGBA, rgb []byte, w, h int) {
	for y := range h {
		srcRow := rgb[y*w*3:]
		dstRow := dst.Pix[y*dst.Stride:]
		for x := range w {
			si := x * 3
			di := x * 4
			dstRow[di] = srcRow[si]
			dstRow[di+1] = srcRow[si+1]
			dstRow[di+2] = srcRow[si+2]
			dstRow[di+3] = 255
		}
	}
}

// writePreprocessed maps buf in place via ViewWrite and writes resized NHWC
// pixels directly into native tensor memory using the vision.Preprocess*Into
// helper matching dtype (u8, i8, or f32).
func writePreprocessed(buf *litert.TensorBuffer, img image.Image, cfg vision.Config, dtype litert.ElementType) error {
	switch dtype {
	case litert.ElementUInt8:
		return buf.ViewWrite(func(dst []uint8) error {
			_, err := vision.PreprocessUint8Into(dst, img, cfg)
			return err
		})
	case litert.ElementInt8:
		return buf.ViewWrite(func(dst []int8) error {
			_, err := vision.PreprocessInt8Into(dst, img, cfg)
			return err
		})
	case litert.ElementFloat32:
		return buf.ViewWrite(func(dst []float32) error {
			_, err := vision.PreprocessFloat32Into(dst, img, cfg)
			return err
		})
	default:
		return fmt.Errorf("unsupported input element type %s", dtype)
	}
}
