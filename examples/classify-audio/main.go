// Command classify-audio decodes a WAV recording, prepares mono 16 kHz audio
// or log-mel spectrogram features, runs a .tflite audio classifier, and prints
// the top-K predicted classes.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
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
	mono := audio.PreparePCM(pcm, *sampleRate)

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

	sig := eng.DefaultSignature()
	inSpec := sig.Inputs()[0]

	var features []float32
	if len(inSpec.Type.Shape) >= 2 && inSpec.Type.Shape[len(inSpec.Type.Shape)-1] == 64 {
		ext, melErr := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
		if melErr != nil {
			return melErr
		}
		feats, _ := ext.Extract(mono)
		features = feats
	} else {
		features = mono
	}

	if want, ok := inSpec.Type.NumElements(); ok && len(features) != want {
		padded := make([]float32, want)
		copy(padded, features)
		features = padded
	}

	outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: features})
	if err != nil {
		return err
	}

	outSpec := sig.Outputs()[0]
	scores, err := litert.OutputSlice[float32](outputs, outSpec.Name)
	if err != nil {
		return err
	}
	labels := loadModelLabels(eng, *labelsPath)
	for _, cls := range vision.ClassifyTopK(tensor.Softmax(scores), labels, *topK) {
		fmt.Printf("[%d] %-30s %.4f\n", cls.Index, cls.Label, cls.Score)
	}
	return nil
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
