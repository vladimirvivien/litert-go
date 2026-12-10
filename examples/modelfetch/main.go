// Command modelfetch resolves and downloads a .tflite model from Hugging Face
// (owner/repo/.../model.tflite) or a direct HTTP(S) URL and prints the local
// cached file path to stdout.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/modelfetch"
)

// main parses CLI flags, downloads and caches the requested .tflite model via
// modelfetch.Fetch, and prints the local file path to stdout.
func main() {
	modelRef := flag.String("model", "", "Hugging Face ref (owner/repo/model.tflite) or direct HTTP(S) URL")
	dir := flag.String("dir", "", "destination directory (defaults to LITERT_MODELS_DIR or user cache dir)")
	filename := flag.String("filename", "", "optional destination filename override")
	sha256Hex := flag.String("sha256", "", "optional expected SHA-256 hex digest")
	token := flag.String("token", "", "optional Bearer auth token (defaults to HF_TOKEN for Hugging Face)")
	quiet := flag.Bool("q", false, "suppress progress output on stderr")
	flag.Parse()

	if strings.TrimSpace(*modelRef) == "" {
		fmt.Fprintln(os.Stderr, "usage: modelfetch -model owner/repo/model.tflite|https://.../model.tflite [-dir path] [-sha256 hex]")
		os.Exit(2)
	}

	var opts []modelfetch.Option
	if *dir != "" {
		opts = append(opts, modelfetch.WithDir(*dir))
	}
	if *filename != "" {
		opts = append(opts, modelfetch.WithFilename(*filename))
	}
	if *sha256Hex != "" {
		opts = append(opts, modelfetch.WithSHA256(*sha256Hex))
	}
	if *token != "" {
		opts = append(opts, modelfetch.WithAuthToken(*token))
	}
	if !*quiet {
		opts = append(opts, modelfetch.WithProgress(func(downloaded, total int64, pct float64) {
			if total > 0 {
				fmt.Fprintf(os.Stderr, "\rDownloading: %.1f%% (%.2f / %.2f MiB)",
					pct, float64(downloaded)/(1024*1024), float64(total)/(1024*1024))
			} else {
				fmt.Fprintf(os.Stderr, "\rDownloading: %.2f MiB", float64(downloaded)/(1024*1024))
			}
		}))
	}

	outPath, err := modelfetch.Fetch(context.Background(), *modelRef, opts...)
	if !*quiet {
		fmt.Fprintln(os.Stderr)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "modelfetch: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(outPath)
}
