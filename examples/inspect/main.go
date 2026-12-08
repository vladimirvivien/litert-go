// Command inspect prints LiteRT runtime ABI, model signatures, tensor shapes,
// element types, quantization parameters, embedded TFLITE_METADATA, and ZIP
// associated files.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"sort"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "inspect: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "", "path to .tflite model file")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	metaKey := flag.String("meta", "", "optional model metadata key to inspect")
	flag.Parse()

	if *modelPath == "" {
		return fmt.Errorf("usage: inspect -model path/to/model.tflite [-lib dir] [-meta key]")
	}

	opts := []litert.OpenOption{
		litert.WithLogSeverity(litert.LogWarning),
	}
	if *libDir != "" {
		opts = append(opts, litert.WithLibDir(*libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}

	eng, err := litert.Open(context.Background(), *modelPath, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	if abi, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		fmt.Printf("LiteRT ABI: %s\n", abi)
	}
	fmt.Printf("Model: %s\n", *modelPath)

	sigs := eng.Signatures()
	if len(sigs) == 0 {
		sigs = []*litert.Signature{eng.DefaultSignature()}
	}
	for _, sig := range sigs {
		fmt.Printf("\nSignature [%d] %s:\n", sig.Index(), sig.String())
		for i, in := range sig.Inputs() {
			printTensor("  input", i, in)
		}
		for i, out := range sig.Outputs() {
			printTensor("  output", i, out)
		}
	}

	if meta, pmErr := eng.ParsedMetadata(); pmErr == nil {
		printParsedMetadata(meta)
	}
	if files, fErr := litert.ReadAssociatedFiles(*modelPath); fErr == nil && len(files) > 0 {
		names := make([]string, 0, len(files))
		for name := range files {
			names = append(names, name)
		}
		sort.Strings(names)
		fmt.Println("\nAssociated Files:")
		for _, name := range names {
			fmt.Printf("  %s (%d bytes)\n", name, len(files[name]))
		}
	}

	if *metaKey != "" {
		data, mErr := eng.Metadata(*metaKey)
		if mErr != nil {
			return fmt.Errorf("metadata %q: %w", *metaKey, mErr)
		}
		fmt.Printf("\nMetadata[%q] (%d bytes):\n%s\n", *metaKey, len(data), string(data))
	}
	return nil
}

func printTensor(kind string, idx int, sp litert.TensorSpec) {
	fmt.Printf("%s[%d] %q dtype=%s shape=%v", kind, idx, sp.Name, sp.Type.ElementType, sp.Type.Shape)
	switch sp.Quantization.Type {
	case litert.QuantPerTensor:
		fmt.Printf(" quant=(scale=%g, zp=%d)", sp.Quantization.Scale, sp.Quantization.ZeroPoint)
	case litert.QuantPerChannel:
		fmt.Printf(" quant=per_channel(dim=%d, channels=%d)", sp.Quantization.QuantizedDim, len(sp.Quantization.Scales))
	case litert.QuantBlockWise:
		fmt.Printf(" quant=block_wise(block=%d, scales=%d)", sp.Quantization.BlockSize, len(sp.Quantization.Scales))
	}
	fmt.Println()
}

func printParsedMetadata(meta *litert.ModelMetadata) {
	fmt.Printf("\nTFLITE_METADATA:\n")
	if meta.Name != "" {
		fmt.Printf("  name=%q version=%q author=%q license=%q\n", meta.Name, meta.Version, meta.Author, meta.License)
	}
	if meta.Description != "" {
		fmt.Printf("  description=%q\n", meta.Description)
	}
	for i, in := range meta.Inputs {
		if in.Name != "" || in.Content != nil || in.Normalization != nil || in.ScoreThresholding != nil || len(in.AssociatedFiles) > 0 {
			fmt.Printf("  input[%d] %q", i, in.Name)
			printTensorMetaDetails(in)
			fmt.Println()
		}
	}
	for i, out := range meta.Outputs {
		if out.Name != "" || out.Content != nil || out.ScoreThresholding != nil || len(out.AssociatedFiles) > 0 {
			fmt.Printf("  output[%d] %q", i, out.Name)
			printTensorMetaDetails(out)
			fmt.Println()
		}
	}
}

func printTensorMetaDetails(tm litert.TensorMetadata) {
	if tm.Content != nil {
		switch tm.Content.Type {
		case litert.ContentImage:
			if tm.Content.Image != nil {
				fmt.Printf(" content=IMAGE(color=%s", tm.Content.Image.ColorSpace)
				if tm.Content.Image.DefaultSize != nil {
					fmt.Printf(", size=%dx%d", tm.Content.Image.DefaultSize.Width, tm.Content.Image.DefaultSize.Height)
				}
				fmt.Print(")")
			} else {
				fmt.Printf(" content=IMAGE")
			}
		case litert.ContentBoundingBox:
			if tm.Content.BoundingBox != nil {
				fmt.Printf(" content=BBOX(type=%s, coord=%s, idx=%v)", tm.Content.BoundingBox.Type, tm.Content.BoundingBox.CoordinateType, tm.Content.BoundingBox.Index)
			} else {
				fmt.Printf(" content=BBOX")
			}
		case litert.ContentAudio:
			if tm.Content.Audio != nil {
				fmt.Printf(" content=AUDIO(rate=%d, ch=%d)", tm.Content.Audio.SampleRate, tm.Content.Audio.Channels)
			} else {
				fmt.Printf(" content=AUDIO")
			}
		default:
			fmt.Printf(" content=%s", tm.Content.Type)
		}
	}
	if tm.Normalization != nil {
		fmt.Printf(" norm(mean=%v, std=%v)", tm.Normalization.Mean, tm.Normalization.Std)
	}
	if tm.ScoreThresholding != nil {
		fmt.Printf(" threshold=%.3f", tm.ScoreThresholding.GlobalThreshold)
	}
	for _, af := range tm.AssociatedFiles {
		fmt.Printf(" file=%s(%s, %d bytes)", af.Name, af.Type, len(af.Data))
	}
}
