// Command libfetch downloads the LiteRT prebuilt shared libraries from Google
// Cloud Storage or a custom HTTP(S) URL and prints the destination directory
// to stdout.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
)

type vendorFlag []libfetch.Vendor

func (v *vendorFlag) String() string {
	parts := make([]string, len(*v))
	for i, item := range *v {
		parts[i] = string(item)
	}
	return strings.Join(parts, ",")
}

func (v *vendorFlag) Set(raw string) error {
	for tok := range strings.SplitSeq(raw, ",") {
		part := strings.TrimSpace(tok)
		if part == "" {
			return fmt.Errorf("empty vendor name in %q", raw)
		}
		parsed, err := libfetch.ParseVendor(part)
		if err != nil {
			return err
		}
		*v = append(*v, parsed)
	}
	return nil
}

type cliConfig struct {
	target    string
	sha256Hex string
	dir       string
	platform  string
	gpu       bool
	vendors   []libfetch.Vendor
	quiet     bool
}

func parseCLI(args []string) (cliConfig, error) {
	fs := flag.NewFlagSet("libfetch", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	version := fs.String("version", libfetch.LatestVersion, "LiteRT GCS release version (e.g. latest or 2.5.0)")
	rawURL := fs.String("url", "", "custom HTTP(S) archive (.zip/.tar.gz/.tgz) or shared library URL (overrides -version)")
	sha256Hex := fs.String("sha256", "", "optional expected SHA-256 hex digest for -url downloads")
	dir := fs.String("dir", "", "destination directory (defaults to user cache dir)")
	platform := fs.String("platform", "", "override bucket platform (e.g. linux_x86_64)")
	gpu := fs.Bool("gpu", true, "include GPU accelerator libraries (and DXC on windows_x86_64)")
	var vendors vendorFlag
	fs.Var(&vendors, "vendor", "optional NPU vendor plugin bundle (repeatable or comma-separated: apple_coreai, intel_openvino, qualcomm, nvidia, mediatek, google_tensor, all)")
	quiet := fs.Bool("q", false, "suppress progress logs on stderr")

	if err := fs.Parse(args); err != nil {
		return cliConfig{}, err
	}

	target := *version
	if *rawURL != "" {
		if len(vendors) > 0 {
			return cliConfig{}, fmt.Errorf("-vendor cannot be used with -url")
		}
		target = *rawURL
	}

	return cliConfig{
		target:    target,
		sha256Hex: *sha256Hex,
		dir:       *dir,
		platform:  *platform,
		gpu:       *gpu,
		vendors:   []libfetch.Vendor(vendors),
		quiet:     *quiet,
	}, nil
}

func (c cliConfig) options(stderr io.Writer) []libfetch.Option {
	opts := []libfetch.Option{libfetch.WithGPUSupport(c.gpu)}
	if c.dir != "" {
		opts = append(opts, libfetch.WithDir(c.dir))
	}
	if c.platform != "" {
		opts = append(opts, libfetch.WithPlatform(c.platform))
	}
	if c.sha256Hex != "" {
		opts = append(opts, libfetch.WithSHA256(c.sha256Hex))
	}
	for _, v := range c.vendors {
		opts = append(opts, libfetch.WithVendor(v))
	}
	if !c.quiet && stderr != nil {
		opts = append(opts, libfetch.WithLogf(func(format string, args ...any) {
			fmt.Fprintf(stderr, format+"\n", args...)
		}))
	}
	return opts
}

// main parses CLI flags, downloads and verifies the requested LiteRT prebuilt
// shared libraries via libfetch.Fetch, and prints the target directory path to
// stdout.
func main() {
	cfg, err := parseCLI(os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "libfetch: %v\n", err)
		os.Exit(2)
	}

	outDir, err := libfetch.Fetch(context.Background(), cfg.target, cfg.options(os.Stderr)...)
	if err != nil {
		fmt.Fprintf(os.Stderr, "libfetch: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(outDir)
}
