// Command detect-objects runs an object detection .tflite model on an image
// using a metadata-driven letterbox, NMS, and coordinate restoration pipeline.
package main

import (
	"context"
	"flag"
	"fmt"
	"image/color"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// main executes the detect-objects CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "detect-objects: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, decodes the image, opens the LiteRT engine, and runs a
// letterboxed SSD detection pipeline with NMS, automatic coordinate
// unletterboxing, and label resolution.
func run() error {
	modelPath := flag.String("model", "", "path to object detection .tflite model")
	imagePath := flag.String("image", "", "path to PNG or JPEG image")
	labelsPath := flag.String("labels", "", "optional path to newline-separated label file")
	threshold := flag.Float64("threshold", 0.45, "minimum detection score")
	iouThresh := flag.Float64("iou", 0.50, "NMS IoU threshold")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *imagePath == "" {
		return fmt.Errorf("usage: detect-objects -model ssd.tflite -image photo.jpg [-labels labels.txt]")
	}

	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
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
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	detect, err := pipeline.New(eng,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(float32(*threshold)),
			pipeline.NMS(float32(*iouThresh)),
			pipeline.LabelsFile(*labelsPath),
		),
	)
	if err != nil {
		return err
	}

	dets, err := detect.Run(ctx, img)
	if err != nil {
		return err
	}
	for _, d := range dets {
		fmt.Printf("%-20s score=%.3f box=[%.3f, %.3f, %.3f, %.3f]\n",
			d.Label, d.Score, d.Box.YMin, d.Box.XMin, d.Box.YMax, d.Box.XMax)
	}
	return nil
}
