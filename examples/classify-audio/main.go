// Command classify-audio decodes a WAV recording, runs a metadata-driven
// audio pipeline (mono resample + automatic log-mel features), and prints the
// top-K predicted classes.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "classify-audio: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "", "path to audio .tflite model")
	wavPath := flag.String("wav", "", "path to RIFF/WAVE audio file")
	labelsPath := flag.String("labels", "", "optional path to class label file")
	topK := flag.Int("topk", 5, "number of top predictions")
	sampleRate := flag.Int("rate", 16000, "target sample rate (Hz)")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *modelPath == "" || *wavPath == "" {
		return fmt.Errorf("usage: classify-audio -model yamnet.tflite -wav sound.wav [-labels labels.txt]")
	}

	rawWAV, err := os.ReadFile(*wavPath)
	if err != nil {
		return err
	}
	pcm, err := audio.DecodeWAVBytes(rawWAV)
	if err != nil {
		return err
	}

	opts := []litert.OpenOption{
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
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
		pipeline.Audio(pipeline.SampleRate(*sampleRate), pipeline.AutoMel()),
		pipeline.Scores(pipeline.TopK(*topK), pipeline.ScoreSoftmax, pipeline.LabelsFile(*labelsPath)),
	)
	if err != nil {
		return err
	}

	results, err := classify.Run(ctx, pcm)
	if err != nil {
		return err
	}
	for _, cls := range results {
		fmt.Printf("[%d] %-30s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
	return nil
}
