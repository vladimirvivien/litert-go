package main

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestRankMatches(t *testing.T) {
	got := []match{
		{Path: "c.jpg", Similarity: 0.42},
		{Path: "b.jpg", Similarity: 0.91},
		{Path: "a.jpg", Similarity: 0.91},
		{Path: "d.jpg", Similarity: -0.15},
	}
	rankMatches(got)

	want := []match{
		{Path: "a.jpg", Similarity: 0.91},
		{Path: "b.jpg", Similarity: 0.91},
		{Path: "c.jpg", Similarity: 0.42},
		{Path: "d.jpg", Similarity: -0.15},
	}
	if !slices.Equal(got, want) {
		t.Fatalf("rankMatches = %+v, want %+v", got, want)
	}
}

func TestCollectCandidateImages(t *testing.T) {
	dir := t.TempDir()
	sub := filepath.Join(dir, "nested")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatal(err)
	}

	writeDummy := func(path string) {
		t.Helper()
		if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	single := filepath.Join(dir, "direct.png")
	nestedJPG := filepath.Join(sub, "photo.JPG")
	nestedJPEG := filepath.Join(sub, "frame.jpeg")
	ignored := filepath.Join(sub, "notes.txt")
	writeDummy(single)
	writeDummy(nestedJPG)
	writeDummy(nestedJPEG)
	writeDummy(ignored)

	got, err := collectCandidateImages([]string{single, sub})
	if err != nil {
		t.Fatalf("collectCandidateImages: %v", err)
	}
	want := []string{single, nestedJPEG, nestedJPG}
	if !slices.Equal(got, want) {
		t.Fatalf("collectCandidateImages = %v, want %v", got, want)
	}
}

func TestResolveModelPathLocal(t *testing.T) {
	dir := t.TempDir()
	local := filepath.Join(dir, "embed.tflite")
	if err := os.WriteFile(local, []byte("tflite"), 0o600); err != nil {
		t.Fatal(err)
	}

	got, err := resolveModelPath(t.Context(), local)
	if err != nil || got != local {
		t.Fatalf("resolveModelPath(%q) = %q, %v; want %q, nil", local, got, err, local)
	}
	if _, dirErr := resolveModelPath(t.Context(), dir); dirErr == nil {
		t.Fatalf("expected error for directory path %q", dir)
	}
	if _, missingErr := resolveModelPath(t.Context(), filepath.Join(dir, "missing.tflite")); missingErr == nil {
		t.Fatalf("expected error for missing local model path")
	}
}

func TestDecodeImageFile(t *testing.T) {
	dir := t.TempDir()
	imgPath := filepath.Join(dir, "sample.png")
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	img.SetRGBA(0, 0, color.RGBA{R: 120, G: 180, B: 240, A: 255})

	f, err := os.Create(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	if encErr := png.Encode(f, img); encErr != nil {
		_ = f.Close()
		t.Fatal(encErr)
	}
	if closeErr := f.Close(); closeErr != nil {
		t.Fatal(closeErr)
	}

	decoded, err := decodeImageFile(imgPath)
	if err != nil {
		t.Fatalf("decodeImageFile: %v", err)
	}
	if b := decoded.Bounds(); b.Dx() != 8 || b.Dy() != 8 {
		t.Fatalf("decoded bounds = %v, want 8x8", b)
	}
}
