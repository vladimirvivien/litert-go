// Command embed-images extracts L2-normalized visual embeddings from PNG or
// JPEG images using a .tflite image embedder model (defaulting to MediaPipe
// MobileNetV3-Small on Hugging Face) and ranks candidate images by cosine
// similarity against a query image.
package main

import (
	"cmp"
	"context"
	"flag"
	"fmt"
	"image"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/modelfetch"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

const defaultModelRef = "litert-community/MediaPipe-ImageEmbedder-MobileNet-V3-Small/mobilenet_v3_small.tflite"

type match struct {
	Path       string
	Similarity float32
}

// main executes the embed-images CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "embed-images: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, stages the LiteRT runtime and image embedder model,
// binds a reusable Runner to pipeline.Image + pipeline.Embedding, encodes the
// query and candidate images, and prints candidates ranked by cosine similarity.
func run() error {
	modelRef := flag.String("model", defaultModelRef, "local path, Hugging Face ref (owner/repo/model.tflite), or HTTP(S) URL for an image embedder .tflite model")
	queryPath := flag.String("query", "", "path to query PNG or JPEG image")
	threads := flag.Int("threads", 4, "CPU thread count")
	useGPU := flag.Bool("gpu", false, "enable GPU accelerator with CPU fallback")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if *queryPath == "" || flag.NArg() == 0 {
		return fmt.Errorf("usage: embed-images -query query.jpg [-model model.tflite] candidate1.jpg [candidate2.jpg|dir ...]")
	}
	if *threads <= 0 {
		return fmt.Errorf("-threads must be positive")
	}

	candidates, err := collectCandidateImages(flag.Args())
	if err != nil {
		return err
	}
	if len(candidates) == 0 {
		return fmt.Errorf("no candidate PNG or JPEG images found")
	}

	ctx := context.Background()
	dir, err := resolveLibDir(ctx, *libDir)
	if err != nil {
		return err
	}
	modelPath, err := resolveModelPath(ctx, *modelRef)
	if err != nil {
		return err
	}

	queryImg, err := decodeImageFile(*queryPath)
	if err != nil {
		return fmt.Errorf("query %q: %w", *queryPath, err)
	}

	accel := litert.AccelCPU
	if *useGPU {
		accel |= litert.AccelGPU
	}
	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(dir),
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: *threads}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	embed, err := pipeline.New(runner,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Embedding(pipeline.L2Normalize()),
	)
	if err != nil {
		return err
	}

	queryEmb, err := embed.Run(ctx, queryImg)
	if err != nil {
		return fmt.Errorf("embed query %q: %w", *queryPath, err)
	}

	matches := make([]match, 0, len(candidates))
	for _, candPath := range candidates {
		candImg, decErr := decodeImageFile(candPath)
		if decErr != nil {
			return fmt.Errorf("candidate %q: %w", candPath, decErr)
		}
		candEmb, embErr := embed.Run(ctx, candImg)
		if embErr != nil {
			return fmt.Errorf("embed candidate %q: %w", candPath, embErr)
		}
		sim, simErr := tensor.CosineSimilarity(queryEmb, candEmb)
		if simErr != nil {
			return fmt.Errorf("similarity for %q: %w", candPath, simErr)
		}
		matches = append(matches, match{Path: candPath, Similarity: sim})
	}

	rankMatches(matches)

	fmt.Printf("Embedding dim=%d, query=%s\n", len(queryEmb), *queryPath)
	for i, m := range matches {
		fmt.Printf("  %d. %7.4f  %s\n", i+1, m.Similarity, m.Path)
	}
	return nil
}

// resolveLibDir returns flagDir, LITERT_LIB, or downloads the latest LiteRT
// runtime via libfetch.Fetch.
func resolveLibDir(ctx context.Context, flagDir string) (string, error) {
	if flagDir != "" {
		return flagDir, nil
	}
	if envDir := os.Getenv(loader.EnvVar); envDir != "" {
		return envDir, nil
	}
	return libfetch.Fetch(ctx, libfetch.LatestVersion)
}

// resolveModelPath returns ref directly when it points to an existing local
// file, or downloads and caches remote Hugging Face / HTTP(S) model references
// via modelfetch.Fetch.
func resolveModelPath(ctx context.Context, ref string) (string, error) {
	if ref == "" {
		return "", fmt.Errorf("empty -model value")
	}
	info, statErr := os.Stat(ref)
	if statErr == nil {
		if info.IsDir() {
			return "", fmt.Errorf("model path %q is a directory", ref)
		}
		return ref, nil
	}
	if _, rErr := modelfetch.ResolveModelIdentifier(ref); rErr == nil {
		return modelfetch.Fetch(ctx, ref)
	}
	return "", statErr
}

// decodeImageFile reads a PNG or JPEG file from disk and decodes it via pkg/vision.
func decodeImageFile(path string) (image.Image, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return vision.DecodeBytes(raw)
}

// collectCandidateImages expands file and directory arguments into a flat slice
// of candidate PNG/JPEG image paths.
func collectCandidateImages(args []string) ([]string, error) {
	var paths []string
	for _, arg := range args {
		info, err := os.Stat(arg)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() {
			paths = append(paths, arg)
			continue
		}
		walkErr := filepath.WalkDir(arg, func(p string, d fs.DirEntry, wErr error) error {
			if wErr != nil {
				return wErr
			}
			if !d.IsDir() && isSupportedImageExt(p) {
				paths = append(paths, p)
			}
			return nil
		})
		if walkErr != nil {
			return nil, walkErr
		}
	}
	return paths, nil
}

// isSupportedImageExt reports whether path has a .png, .jpg, or .jpeg extension.
func isSupportedImageExt(path string) bool {
	ext := strings.ToLower(filepath.Ext(path))
	return ext == ".png" || ext == ".jpg" || ext == ".jpeg"
}

// rankMatches sorts matches by descending cosine similarity, breaking ties
// deterministically by ascending file path.
func rankMatches(matches []match) {
	slices.SortFunc(matches, func(a, b match) int {
		if c := cmp.Compare(b.Similarity, a.Similarity); c != 0 {
			return c
		}
		return cmp.Compare(a.Path, b.Path)
	})
}
