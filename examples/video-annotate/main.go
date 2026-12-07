// Command video-annotate reads raw RGB24 video frames from stdin, runs a
// 4-output TFLite SSD object detector through a pre-allocated litert.Runner,
// draws bounding boxes and bitmap labels in Go, and writes raw RGBA frames to
// stdout for encoding with ffmpeg.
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
	"strings"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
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

type outputBuffers struct {
	boxes   []float32
	classes []float32
	scores  []float32
	counts  []float32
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

	sig := eng.DefaultSignature()
	inSpecs := sig.Inputs()
	if len(inSpecs) == 0 || len(inSpecs[0].Type.Shape) < 4 {
		return fmt.Errorf("expected NHWC 4D input tensor")
	}
	inSpec := inSpecs[0]
	outSpecs := sig.Outputs()
	if len(outSpecs) < 3 {
		return fmt.Errorf("expected >= 3 detection output tensors, got %d", len(outSpecs))
	}

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	bufs, err := allocOutputBuffers(runner)
	if err != nil {
		return err
	}
	labels := loadModelLabels(eng, cfg.labels)

	preCfg := vision.Config{
		Width:         int(inSpec.Type.Shape[2]),
		Height:        int(inSpec.Type.Shape[1]),
		ResizeMode:    vision.ResizeLetterbox,
		Interpolation: vision.InterpBilinear,
		PadColor:      color.RGBA{R: 114, G: 114, B: 114, A: 255},
	}

	detect := func(img *image.RGBA) ([]tensor.Detection, vision.LetterboxInfo, error) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, vision.LetterboxInfo{}, ctxErr
		}
		lb, wErr := writePreprocessed(runner.Input(0), img, preCfg, inSpec.Type.ElementType)
		if wErr != nil {
			return nil, vision.LetterboxInfo{}, wErr
		}
		if rErr := runner.Run(ctx); rErr != nil {
			return nil, vision.LetterboxInfo{}, rErr
		}
		dets, dErr := decodeRunnerDetections(runner, bufs, float32(cfg.threshold), float32(cfg.iouThresh))
		return dets, lb, dErr
	}

	start := time.Now()
	frames, totalDets, err := annotateStream(os.Stdin, os.Stdout, cfg.width, cfg.height, detect, labels)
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
	detect func(img *image.RGBA) ([]tensor.Detection, vision.LetterboxInfo, error),
	labels []string,
) (frames, totalDets int, err error) {
	if width <= 0 || height <= 0 {
		return 0, 0, fmt.Errorf("invalid frame dimensions %dx%d", width, height)
	}
	rawRGB := make([]byte, width*height*3)
	for {
		if _, readErr := io.ReadFull(in, rawRGB); readErr != nil {
			if errors.Is(readErr, io.EOF) || errors.Is(readErr, io.ErrUnexpectedEOF) {
				return frames, totalDets, nil
			}
			return frames, totalDets, fmt.Errorf("read frame %d: %w", frames, readErr)
		}

		img, frameErr := vision.FromRGB(rawRGB, width, height, 0)
		if frameErr != nil {
			return frames, totalDets, fmt.Errorf("frame %d: %w", frames, frameErr)
		}

		dets, lb, detErr := detect(img)
		if detErr != nil {
			return frames, totalDets, fmt.Errorf("detect frame %d: %w", frames, detErr)
		}
		for _, d := range dets {
			unboxed := vision.UnletterboxBox(d.Box, lb)
			drawDetection(img, unboxed, resolveLabel(labels, d.ClassID), d.Score, classColor(d.ClassID))
		}
		totalDets += len(dets)

		if _, writeErr := out.Write(img.Pix); writeErr != nil {
			return frames, totalDets, fmt.Errorf("write frame %d: %w", frames, writeErr)
		}
		frames++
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

func allocOutputBuffers(runner *litert.Runner) (*outputBuffers, error) {
	numOut := runner.NumOutputs()
	if numOut < 3 {
		return nil, fmt.Errorf("expected >= 3 detection output tensors, got %d", numOut)
	}
	sizes := make([]int, numOut)
	for i := range numOut {
		sz, err := runner.Output(i).PackedSize()
		if err != nil {
			return nil, fmt.Errorf("output[%d] packed size: %w", i, err)
		}
		if sz == 0 || sz%4 != 0 {
			return nil, fmt.Errorf("output[%d] invalid float32 byte size %d", i, sz)
		}
		sizes[i] = int(sz / 4)
	}
	bufs := &outputBuffers{
		boxes:   make([]float32, sizes[0]),
		classes: make([]float32, sizes[1]),
		scores:  make([]float32, sizes[2]),
	}
	if len(sizes) >= 4 {
		bufs.counts = make([]float32, sizes[3])
	}
	return bufs, nil
}

func decodeRunnerDetections(
	runner *litert.Runner,
	bufs *outputBuffers,
	threshold float32,
	iouThresh float32,
) ([]tensor.Detection, error) {
	if err := litert.ReadSliceInto(runner.Output(0), bufs.boxes); err != nil {
		return nil, err
	}
	if err := litert.ReadSliceInto(runner.Output(1), bufs.classes); err != nil {
		return nil, err
	}
	if err := litert.ReadSliceInto(runner.Output(2), bufs.scores); err != nil {
		return nil, err
	}
	numDet := len(bufs.scores)
	if bufs.counts != nil && runner.NumOutputs() >= 4 {
		if err := litert.ReadSliceInto(runner.Output(3), bufs.counts); err == nil && len(bufs.counts) > 0 {
			numDet = min(numDet, int(bufs.counts[0]))
		}
	}
	dets, err := vision.DecodeDetections(bufs.boxes, bufs.classes, bufs.scores, numDet, threshold)
	if err != nil {
		return nil, err
	}
	return tensor.NMS(dets, iouThresh), nil
}

func writePreprocessed(
	buf *litert.TensorBuffer,
	img image.Image,
	cfg vision.Config,
	dtype litert.ElementType,
) (vision.LetterboxInfo, error) {
	switch dtype {
	case litert.ElementUInt8:
		data, lb, err := vision.PreprocessUint8(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	case litert.ElementInt8:
		data, lb, err := vision.PreprocessInt8(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	case litert.ElementFloat32:
		data, lb, err := vision.PreprocessFloat32(img, cfg)
		if err != nil {
			return lb, err
		}
		return lb, litert.WriteSlice(buf, data)
	default:
		return vision.LetterboxInfo{}, fmt.Errorf("unsupported input element type %s", dtype)
	}
}

func resolveLabel(labels []string, classID int) string {
	if classID >= 0 && classID < len(labels) && labels[classID] != "" {
		return labels[classID]
	}
	return fmt.Sprintf("class_%d", classID)
}

func loadModelLabels(eng *litert.Engine, path string) []string {
	if path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		return splitLabels(raw)
	}
	meta, err := eng.ParsedMetadata()
	if err != nil {
		return nil
	}
	if raw := findLabelBytes(eng, meta); len(raw) > 0 {
		return splitLabels(raw)
	}
	return nil
}

func findLabelBytes(eng *litert.Engine, meta *litert.ModelMetadata) []byte {
	tryFiles := func(files []litert.AssociatedFile) []byte {
		for _, af := range files {
			if af.Type != "TENSOR_AXIS_LABELS" && af.Type != "TENSOR_VALUE_LABELS" {
				continue
			}
			if len(af.Data) > 0 {
				return af.Data
			}
			if raw, err := eng.AssociatedFile(af.Name); err == nil {
				return raw
			}
		}
		return nil
	}
	for _, out := range meta.Outputs {
		if b := tryFiles(out.AssociatedFiles); len(b) > 0 {
			return b
		}
	}
	return tryFiles(meta.AssociatedFiles)
}

func splitLabels(raw []byte) []string {
	s := strings.TrimSuffix(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	if s == "" {
		return nil
	}
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	return lines
}
