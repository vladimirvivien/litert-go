// Command inspect prints LiteRT runtime ABI, model signatures, tensor shapes,
// element types, quantization parameters, embedded TFLITE_METADATA, and ZIP
// associated files.
package main

import (
	"context"
	"flag"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

// main executes the inspect CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "inspect: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, opens the .tflite model, and prints the runtime ABI
// version, every signature's tensor specs and quantization parameters, parsed
// TFLITE_METADATA, ZIP associated files, and an optional raw metadata entry.
func run() error {
	modelPath := flag.String("model", "", "path to .tflite model file")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	metaKey := flag.String("meta", "", "optional model metadata key to inspect")
	flag.Parse()

	if *modelPath == "" {
		return fmt.Errorf("usage: inspect -model path/to/model.tflite [-lib dir] [-meta key]")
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

	if abi, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		fmt.Printf("LiteRT ABI: %s\n", abi)
	}
	if accels, accErr := eng.Accelerators(); accErr == nil && len(accels) > 0 {
		parts := make([]string, len(accels))
		for i, a := range accels {
			parts[i] = a.String()
		}
		fmt.Printf("Accelerators: %s\n", strings.Join(parts, ", "))
	}
	fmt.Printf("Model: %s\n", *modelPath)

	sigs := eng.Signatures()
	if len(sigs) == 0 {
		if def := eng.DefaultSignature(); def != nil {
			sigs = []*litert.Signature{def}
		}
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
		fmt.Println("\nAssociated Files:")
		for _, name := range slices.Sorted(maps.Keys(files)) {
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

// printTensor formats one input or output TensorSpec including its index,
// name, element dtype, shape, and quantization parameters when quantized.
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

// printParsedMetadata displays top-level TFLITE_METADATA model attributes and
// per-tensor input/output metadata sections when present.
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
	if meta.Detector != nil {
		fmt.Printf("  detector=DETECTOR_METADATA anchors=%d", len(meta.Detector.Anchors))
		if d := meta.Detector.Decoding; d != nil {
			fmt.Printf(" boxes=%d classes=%d coords=%d expBox=%t sigmoid=%t",
				d.NumBoxes, d.NumClasses, d.NumCoords, d.ApplyExponentialOnBoxSize, d.SigmoidScore)
		}
		fmt.Println()
	}
}

// printTensorMetaDetails appends content properties (image, bounding box, or
// audio), normalization statistics, score thresholds, and associated file
// summaries for a single TensorMetadata entry.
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
