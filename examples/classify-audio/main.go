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
	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
)

// main executes the classify-audio CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "classify-audio: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, decodes a WAV file, compiles the model on CPU, and
// executes a pipeline.Audio + pipeline.Scores classifier with automatic
// resampling and log-mel spectrogram extraction.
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
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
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
