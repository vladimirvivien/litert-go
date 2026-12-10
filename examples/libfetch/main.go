// Command libfetch downloads the LiteRT prebuilt shared libraries from Google
// Cloud Storage or a custom HTTP(S) URL and prints the destination directory
// to stdout.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
)

// main parses CLI flags, downloads and verifies the requested LiteRT prebuilt
// shared libraries via libfetch.Fetch, and prints the target directory path to
// stdout.
func main() {
	version := flag.String("version", libfetch.LatestVersion, "LiteRT GCS release version (e.g. latest or 2.4.1)")
	rawURL := flag.String("url", "", "custom HTTP(S) archive (.zip/.tar.gz/.tgz) or shared library URL (overrides -version)")
	sha256Hex := flag.String("sha256", "", "optional expected SHA-256 hex digest for -url downloads")
	dir := flag.String("dir", "", "destination directory (defaults to user cache dir)")
	platform := flag.String("platform", "", "override bucket platform (e.g. linux_x86_64)")
	quiet := flag.Bool("q", false, "suppress progress logs on stderr")
	flag.Parse()

	target := *version
	if *rawURL != "" {
		target = *rawURL
	}

	var opts []libfetch.Option
	if *dir != "" {
		opts = append(opts, libfetch.WithDir(*dir))
	}
	if *platform != "" {
		opts = append(opts, libfetch.WithPlatform(*platform))
	}
	if *sha256Hex != "" {
		opts = append(opts, libfetch.WithSHA256(*sha256Hex))
	}
	if !*quiet {
		opts = append(opts, libfetch.WithLogf(func(format string, args ...any) {
			fmt.Fprintf(os.Stderr, format+"\n", args...)
		}))
	}

	outDir, err := libfetch.Fetch(context.Background(), target, opts...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "libfetch: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(outDir)
}
