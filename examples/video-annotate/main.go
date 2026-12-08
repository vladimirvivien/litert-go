// Command video-annotate reads raw RGB24 video frames from stdin, runs a
// TFLite SSD object detector via pkg/pipeline over a pre-allocated
// litert.Runner, draws bounding boxes and bitmap labels in Go, and writes raw
// RGBA frames to stdout for encoding with ffmpeg.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"io"
	"os"
	"os/signal"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

type config struct {
	modelPath string
	width     int
	height    int
	labels    string
	threshold float64
	iouThresh float64
	threads   int
	useGPU    bool
	libDir    string
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "video-annotate: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	var cfg config
	flag.StringVar(&cfg.modelPath, "model", "", "path to 4-output TFLite SSD object detection model")
	flag.IntVar(&cfg.width, "width", 640, "input/output raw frame width in pixels")
	flag.IntVar(&cfg.height, "height", 360, "input/output raw frame height in pixels")
	flag.StringVar(&cfg.labels, "labels", "", "optional path to newline-separated label file")
	flag.Float64Var(&cfg.threshold, "threshold", 0.45, "minimum detection score")
	flag.Float64Var(&cfg.iouThresh, "iou", 0.50, "NMS IoU threshold")
	flag.IntVar(&cfg.threads, "threads", 4, "CPU thread count")
	flag.BoolVar(&cfg.useGPU, "gpu", false, "enable GPU accelerator with CPU fallback")
	flag.StringVar(&cfg.libDir, "lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if cfg.modelPath == "" || cfg.width <= 0 || cfg.height <= 0 {
		return fmt.Errorf("usage: video-annotate -model ssd.tflite [-width 640 -height 360] < raw_rgb24 > raw_rgba")
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	eng, err := openEngine(ctx, cfg)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	detectPipe, err := pipeline.New(runner,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.Interpolation(vision.InterpBilinear),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(float32(cfg.threshold)),
			pipeline.NMS(float32(cfg.iouThresh)),
			pipeline.LabelsFile(cfg.labels),
		),
	)
	if err != nil {
		return err
	}

	detect := func(img image.Image) ([]pipeline.Detection, error) {
		return detectPipe.Run(ctx, img)
	}

	start := time.Now()
	frames, totalDets, err := annotateStream(os.Stdin, os.Stdout, cfg.width, cfg.height, detect)
	if err != nil {
		return err
	}
	elapsed := time.Since(start)
	procFPS := 0.0
	if elapsed > 0 {
		procFPS = float64(frames) / elapsed.Seconds()
	}
	fmt.Fprintf(os.Stderr, "Annotated %d frames (%dx%d, %d detections) in %v (%.1f FPS)\n",
		frames, cfg.width, cfg.height, totalDets, elapsed.Round(time.Millisecond), procFPS)
	return nil
}

func annotateStream(
	in io.Reader,
	out io.Writer,
	width int,
	height int,
	detect func(img image.Image) ([]pipeline.Detection, error),
) (frames, totalDets int, err error) {
	if width <= 0 || height <= 0 {
		return 0, 0, fmt.Errorf("invalid frame dimensions %dx%d", width, height)
	}
	rawRGB := make([]byte, width*height*3)
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for {
		if _, readErr := io.ReadFull(in, rawRGB); readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return frames, totalDets, nil
			}
			return frames, totalDets, fmt.Errorf("read frame %d: %w", frames, readErr)
		}

		copyRGB24ToRGBA(img, rawRGB, width, height)

		dets, detErr := detect(img)
		if detErr != nil {
			return frames, totalDets, fmt.Errorf("detect frame %d: %w", frames, detErr)
		}
		for _, d := range dets {
			drawDetection(img, d.Box, d.Label, d.Score, classColor(d.ClassID))
		}
		totalDets += len(dets)

		if _, writeErr := out.Write(img.Pix); writeErr != nil {
			return frames, totalDets, fmt.Errorf("write frame %d: %w", frames, writeErr)
		}
		frames++
	}
}

func copyRGB24ToRGBA(dst *image.RGBA, rgb []byte, width, height int) {
	for y := range height {
		srcRow := rgb[y*width*3:]
		dstRow := dst.Pix[y*dst.Stride:]
		for x := range width {
			si := x * 3
			di := x * 4
			dstRow[di] = srcRow[si]
			dstRow[di+1] = srcRow[si+1]
			dstRow[di+2] = srcRow[si+2]
			dstRow[di+3] = 255
		}
	}
}

func openEngine(ctx context.Context, cfg config) (*litert.Engine, error) {
	accel := litert.AccelCPU
	if cfg.useGPU {
		accel |= litert.AccelGPU
	}
	opts := []litert.OpenOption{
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: cfg.threads}),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if cfg.libDir != "" {
		opts = append(opts, litert.WithLibDir(cfg.libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}
	return litert.Open(ctx, cfg.modelPath, opts...)
}
