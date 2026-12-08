// Command classify-image preprocesses an image file, runs a .tflite image
// classification pipeline, and prints the top-K predicted classes.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "classify-image: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "", "path to image classification .tflite model")
	imagePath := flag.String("image", "", "path to PNG or JPEG image")
	labelsPath := flag.String("labels", "", "optional path to newline-separated label file")
	topK := flag.Int("topk", 5, "number of top predictions to display")
	threads := flag.Int("threads", 4, "CPU thread count")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *imagePath == "" {
		return fmt.Errorf("usage: classify-image -model model.tflite -image photo.jpg [-labels labels.txt]")
	}

	rawImg, err := os.ReadFile(*imagePath)
	if err != nil {
		return err
	}
	img, err := vision.DecodeBytes(rawImg)
	if err != nil {
		return err
	}

	opts := []litert.OpenOption{
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: *threads}),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if *libDir != "" {
		opts = append(opts, litert.WithLibDir(*libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, *modelPath, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	classify, err := pipeline.New(eng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(*topK), pipeline.LabelsFile(*labelsPath)),
	)
	if err != nil {
		return err
	}

	results, err := classify.Run(ctx, img)
	if err != nil {
		return err
	}
	for _, cls := range results {
		fmt.Printf("[%d] %-30s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
	return nil
}
