// Package libfetch downloads and stages LiteRT prebuilt shared libraries
// (libLiteRt, GPU accelerators, optional vendor NPU plugins, and on Windows
// x64, DirectX Shader Compiler DLLs) using streaming I/O and cryptographic
// verification.
//
// Callers pass an explicit target to Fetch: a Google Storage LiteRT release
// version (such as LatestVersion or "2.5.0") or a full HTTP(S) URL pointing to
// a shared library (.so, .dylib, .dll) or archive (.zip, .tar.gz, .tgz).
//
// By default, GCS release downloads stage the core runtime and GPU
// accelerators (WithGPUSupport(true)) and exclude optional vendor NPU plugins.
// Pass WithGPUSupport(false) for a core-only download, or repeatable
// WithVendor calls to add vendor NPU compiler plugins and dispatch libraries.
package libfetch

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/md5"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

type dirLock struct {
	ch   chan struct{}
	refs int
}

var (
	dirLocksMu sync.Mutex
	dirLocks   = make(map[string]*dirLock)
)

func lockDir(ctx context.Context, dir string) (func(), error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	key, err := filepath.Abs(dir)
	if err != nil {
		key = filepath.Clean(dir)
	}
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}

	dirLocksMu.Lock()
	dl, ok := dirLocks[key]
	if !ok {
		dl = &dirLock{ch: make(chan struct{}, 1)}
		dirLocks[key] = dl
	}
	dl.refs++
	dirLocksMu.Unlock()

	releaseRef := func() {
		dirLocksMu.Lock()
		dl.refs--
		if dl.refs == 0 {
			delete(dirLocks, key)
		}
		dirLocksMu.Unlock()
	}

	var done <-chan struct{}
	if ctx != nil {
		done = ctx.Done()
	}
	select {
	case dl.ch <- struct{}{}:
	case <-done:
		releaseRef()
		return nil, ctx.Err()
	}

	return func() {
		<-dl.ch
		releaseRef()
	}, nil
}

// LatestVersion selects Google's rolling "latest" LiteRT prebuilt release
// prefix on Google Cloud Storage.
const LatestVersion = "latest"

const (
	defaultBucketBaseURL  = "https://storage.googleapis.com/litert"
	defaultStorageAPIBase = "https://storage.googleapis.com"
	defaultDXCURL         = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2602.24/dxc_2026_05_27.zip"
	defaultDXCSHA256      = "cf658aacf070d3045e31b8f1f8a696c2945f37c1095019481ef7c513368db3b4"
	dxcManifestName       = ".dxc.sha256"
	urlManifestName       = ".url.sha256"
	maxArchiveFileBytes   = 512 << 20 // 512 MiB per extracted shared library
)

// Vendor identifies an optional LiteRT NPU vendor plugin bundle hosted inside
// a GCS release prefix.
type Vendor string

const (
	VendorAppleCoreAI   Vendor = "apple_coreai"
	VendorIntelOpenVINO Vendor = "intel_openvino"
	VendorQualcomm      Vendor = "qualcomm"
	VendorNvidia        Vendor = "nvidia"
	VendorMediaTek      Vendor = "mediatek"
	VendorGoogleTensor  Vendor = "google_tensor"
	VendorAll           Vendor = "all"
)

// ParseVendor parses a vendor name or common alias into a canonical Vendor value.
func ParseVendor(s string) (Vendor, error) {
	norm := strings.ToLower(strings.TrimSpace(s))
	if norm == "" {
		return "", fmt.Errorf("libfetch: vendor name cannot be empty")
	}
	norm = strings.ReplaceAll(norm, "-", "")
	norm = strings.ReplaceAll(norm, "_", "")
	switch norm {
	case "applecoreai":
		return VendorAppleCoreAI, nil
	case "intelopenvino", "intel", "openvino":
		return VendorIntelOpenVINO, nil
	case "qualcomm", "qnn":
		return VendorQualcomm, nil
	case "nvidia", "tensorrt", "tensorrtrtx":
		return VendorNvidia, nil
	case "mediatek", "mtk":
		return VendorMediaTek, nil
	case "googletensor":
		return VendorGoogleTensor, nil
	case "all":
		return VendorAll, nil
	default:
		return "", fmt.Errorf("libfetch: unknown vendor %q (expected apple_coreai, intel_openvino, qualcomm, nvidia, mediatek, google_tensor, or all)", s)
	}
}

type config struct {
	dir            string
	platform       string
	sha256Sum      string
	bucketBaseURL  string
	storageAPIBase string
	dxcURL         string
	dxcSHA256      string
	gpuSupport     bool
	includeDXC     bool
	vendors        []Vendor
	client         *http.Client
	logf           func(format string, args ...any)
}

// Option configures Fetch.
type Option func(*config)

// WithDir sets the output directory for downloaded libraries.
func WithDir(dir string) Option { return func(c *config) { c.dir = dir } }

// WithPlatform overrides the target bucket platform (e.g. "linux_x86_64").
func WithPlatform(p string) Option { return func(c *config) { c.platform = p } }

// WithSHA256 verifies a custom HTTP(S) library or archive download against the
// expected lowercase or uppercase 64-character hex SHA-256 digest.
func WithSHA256(checksumHex string) Option {
	return func(c *config) { c.sha256Sum = strings.TrimSpace(checksumHex) }
}

// WithHTTPClient supplies a custom HTTP client for downloads.
func WithHTTPClient(hc *http.Client) Option { return func(c *config) { c.client = hc } }

// WithLogf configures progress logging.
func WithLogf(fn func(format string, args ...any)) Option {
	return func(c *config) { c.logf = fn }
}

// WithGPUSupport toggles downloading GPU accelerator shared libraries
// (WebGPU, Metal, CL/GL) and Windows x64 DirectX Shader Compiler DLLs
// (enabled by default).
func WithGPUSupport(enabled bool) Option {
	return func(c *config) { c.gpuSupport = enabled }
}

// WithIncludeDXC toggles downloading DirectX Shader Compiler DLLs on
// windows_x86_64 when GPU support is enabled (enabled by default).
func WithIncludeDXC(include bool) Option {
	return func(c *config) { c.includeDXC = include }
}

// WithVendor opts into downloading a vendor NPU compiler plugin and dispatch
// library bundle from a GCS release prefix. Repeat WithVendor to stage
// multiple vendors, or pass VendorAll to stage every vendor plugin published
// for the target platform.
func WithVendor(v Vendor) Option {
	return func(c *config) { c.vendors = append(c.vendors, v) }
}

// DefaultDirFor returns the default cache directory for an explicit version
// (e.g. LatestVersion or "2.5.0") and platform (defaults to Platform() when empty).
func DefaultDirFor(version, platform string) (string, error) {
	version = strings.TrimSpace(version)
	if version == "" {
		return "", fmt.Errorf("libfetch: version is required")
	}
	if err := validateVersionSegment(version); err != nil {
		return "", err
	}
	if platform == "" {
		var err error
		platform, err = Platform()
		if err != nil {
			return "", err
		}
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("libfetch: cache dir: %w", err)
	}
	return filepath.Join(base, "litert-go", "lib", version, platform), nil
}

// DefaultDirForURL returns the default cache directory for a custom HTTP(S)
// library or archive URL and platform (defaults to Platform() when empty).
func DefaultDirForURL(rawURL, platform string) (string, error) {
	rawURL = strings.TrimSpace(rawURL)
	if !isHTTPURL(rawURL) {
		return "", fmt.Errorf("libfetch: invalid URL %q", rawURL)
	}
	if platform == "" {
		var err error
		platform, err = Platform()
		if err != nil {
			return "", err
		}
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return "", fmt.Errorf("libfetch: cache dir: %w", err)
	}
	sum := sha256.Sum256([]byte(rawURL))
	key := hex.EncodeToString(sum[:8])
	return filepath.Join(base, "litert-go", "lib", "url", key, platform), nil
}

// Platform returns the LiteRT release bucket platform name for the current OS
// and architecture.
func Platform() (string, error) {
	return PlatformFor(runtime.GOOS, runtime.GOARCH)
}

// PlatformFor maps GOOS and GOARCH values to the LiteRT release bucket
// platform name. Empty values default to runtime.GOOS and runtime.GOARCH.
func PlatformFor(goos, goarch string) (string, error) {
	if goos == "" {
		goos = runtime.GOOS
	}
	if goarch == "" {
		goarch = runtime.GOARCH
	}
	switch strings.ToLower(goos) + "/" + strings.ToLower(goarch) {
	case "windows/amd64", "windows/x86_64":
		return "windows_x86_64", nil
	case "windows/arm64", "windows/aarch64":
		return "windows_arm64", nil
	case "linux/amd64", "linux/x86_64":
		return "linux_x86_64", nil
	case "linux/arm64", "linux/aarch64":
		return "linux_arm64", nil
	case "darwin/arm64", "darwin/aarch64":
		return "macos_arm64", nil
	case "android/arm64", "android/aarch64":
		return "android_arm64", nil
	default:
		return "", fmt.Errorf("libfetch: unsupported platform %s/%s", goos, goarch)
	}
}

var (
	defaultClientOnce sync.Once
	defaultClient     *http.Client
)

func sharedHTTPClient() *http.Client {
	defaultClientOnce.Do(func() {
		var tr *http.Transport
		if base, ok := http.DefaultTransport.(*http.Transport); ok {
			tr = base.Clone()
		} else {
			tr = &http.Transport{Proxy: http.ProxyFromEnvironment}
		}
		tr.TLSHandshakeTimeout = 15 * time.Second
		tr.ResponseHeaderTimeout = 30 * time.Second
		tr.IdleConnTimeout = 60 * time.Second
		defaultClient = &http.Client{Transport: tr}
	})
	return defaultClient
}

// Fetch downloads and verifies LiteRT shared libraries for versionOrURL into
// c.dir (or the default user cache directory) and returns the staged directory.
//
// versionOrURL is required and must be either:
//   - a LiteRT release version hosted on Google Cloud Storage (e.g. LatestVersion or "2.5.0"), or
//   - a full http:// or https:// URL pointing to a shared library (.so, .dylib, .dll)
//     or archive (.zip, .tar.gz, .tgz).
//
// For GCS releases, Fetch downloads the core runtime and GPU accelerators by
// default. Pass WithGPUSupport(false) to fetch the core runtime only, or repeat
// WithVendor to include optional vendor NPU plugins.
//
// When Google Cloud Storage is unreachable and the exact requested target
// directory already contains valid cached libraries matching the requested
// tiers and vendors, Fetch returns that cached directory; otherwise it fails
// immediately.
func Fetch(ctx context.Context, versionOrURL string, opts ...Option) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}

	target := strings.TrimSpace(versionOrURL)
	if target == "" {
		return "", fmt.Errorf("libfetch: version or URL is required (e.g. %q, \"2.5.0\", or \"https://...\")", LatestVersion)
	}

	c := config{
		bucketBaseURL:  defaultBucketBaseURL,
		storageAPIBase: defaultStorageAPIBase,
		dxcURL:         defaultDXCURL,
		dxcSHA256:      defaultDXCSHA256,
		gpuSupport:     true,
		includeDXC:     true,
		logf:           func(string, ...any) {},
	}
	for _, o := range opts {
		if o != nil {
			o(&c)
		}
	}
	if c.logf == nil {
		c.logf = func(string, ...any) {}
	}
	if c.client == nil {
		c.client = sharedHTTPClient()
	}
	if c.sha256Sum != "" {
		if err := validateSHA256Hex(c.sha256Sum); err != nil {
			return "", err
		}
	}
	explicitVendors, allVendors, err := normalizeVendors(c.vendors)
	if err != nil {
		return "", err
	}
	if c.platform == "" {
		p, platErr := Platform()
		if platErr != nil {
			return "", platErr
		}
		c.platform = p
	}

	if isHTTPURL(target) {
		return fetchFromURL(ctx, target, &c)
	}
	return fetchFromGCS(ctx, target, &c, explicitVendors, allVendors)
}

func normalizeVendors(in []Vendor) (explicit []Vendor, all bool, err error) {
	if len(in) == 0 {
		return nil, false, nil
	}
	seen := make(map[Vendor]struct{}, len(in))
	for _, raw := range in {
		v, parseErr := ParseVendor(string(raw))
		if parseErr != nil {
			return nil, false, parseErr
		}
		if v == VendorAll {
			all = true
			continue
		}
		if _, exists := seen[v]; exists {
			continue
		}
		seen[v] = struct{}{}
		explicit = append(explicit, v)
	}
	return explicit, all, nil
}

func shouldIncludeDXC(c *config) bool {
	return c.gpuSupport && c.includeDXC && c.platform == "windows_x86_64"
}

func fetchFromGCS(ctx context.Context, version string, c *config, explicitVendors []Vendor, allVendors bool) (string, error) {
	if err := validateVersionSegment(version); err != nil {
		return "", err
	}
	if c.sha256Sum != "" {
		return "", fmt.Errorf("libfetch: WithSHA256 is only supported for custom HTTP(S) URLs, not GCS release %q", version)
	}
	if c.dir == "" {
		d, err := DefaultDirFor(version, c.platform)
		if err != nil {
			return "", err
		}
		c.dir = d
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return "", ctxErr
	}
	if mkErr := os.MkdirAll(c.dir, 0o755); mkErr != nil {
		return "", fmt.Errorf("libfetch: mkdir %q: %w", c.dir, mkErr)
	}
	unlock, err := lockDir(ctx, c.dir)
	if err != nil {
		return "", err
	}
	defer unlock()

	prefix := fmt.Sprintf("binaries/%s/%s/", version, c.platform)
	items, listErr := listRelease(ctx, c, prefix)
	if listErr != nil {
		if ctx.Err() == nil && isUnreachableError(listErr) && cachedReleaseReady(c, explicitVendors, allVendors) {
			c.logf("gcs unreachable; using cached libraries in %s", c.dir)
			return c.dir, nil
		}
		return "", listErr
	}

	wantVendor := make(map[Vendor]bool, len(explicitVendors))
	for _, v := range explicitVendors {
		wantVendor[v] = true
	}
	matchedVendors := make(map[Vendor]bool, len(explicitVendors))
	matchedAnyVendor := false

	type selectedObject struct {
		name string
		obj  bucketObject
	}
	var selected []selectedObject
	for _, f := range items {
		rel := strings.TrimPrefix(f.Name, prefix)
		if rel == "" || strings.ContainsAny(rel, `/\`) || rel == "." || rel == ".." || filepath.Base(rel) != rel {
			continue
		}
		kind, vendor := classifyArtifact(rel)
		switch kind {
		case artifactCore:
			selected = append(selected, selectedObject{name: rel, obj: f})
		case artifactGPU:
			if c.gpuSupport {
				selected = append(selected, selectedObject{name: rel, obj: f})
			}
		case artifactVendor:
			if allVendors || (vendor != "" && wantVendor[vendor]) {
				selected = append(selected, selectedObject{name: rel, obj: f})
				matchedAnyVendor = true
				if vendor != "" {
					matchedVendors[vendor] = true
				}
			}
		}
	}

	for _, v := range explicitVendors {
		if !matchedVendors[v] {
			return "", fmt.Errorf("libfetch: vendor %q has no prebuilt libraries under %s", v, prefix)
		}
	}
	if allVendors && !matchedAnyVendor {
		return "", fmt.Errorf("libfetch: no vendor NPU libraries under %s", prefix)
	}
	if len(selected) == 0 {
		return "", fmt.Errorf("libfetch: no LiteRT shared libraries under %s", prefix)
	}

	for _, s := range selected {
		if fetchErr := fetchObject(ctx, c, s.name, s.obj); fetchErr != nil {
			return "", fetchErr
		}
	}

	if shouldIncludeDXC(c) {
		if dxcErr := fetchDXC(ctx, c); dxcErr != nil {
			return "", dxcErr
		}
	}
	return c.dir, nil
}

type urlArtifactKind int

const (
	urlKindUnknown urlArtifactKind = iota
	urlKindSharedLib
	urlKindZip
	urlKindTarGz
)

func classifyURLArtifact(rawURL string) (urlArtifactKind, string, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil || parsed.Host == "" {
		return urlKindUnknown, "", fmt.Errorf("libfetch: invalid URL %q", rawURL)
	}
	base := path.Base(parsed.Path)
	if base == "" || base == "/" || base == "." || base == ".." {
		return urlKindUnknown, "", fmt.Errorf("libfetch: URL %q must point to a shared library or archive file", rawURL)
	}
	lower := strings.ToLower(base)
	switch {
	case strings.HasSuffix(lower, ".zip"):
		return urlKindZip, base, nil
	case strings.HasSuffix(lower, ".tar.gz") || strings.HasSuffix(lower, ".tgz"):
		return urlKindTarGz, base, nil
	case isSharedLib(base):
		return urlKindSharedLib, base, nil
	default:
		return urlKindUnknown, "", fmt.Errorf("libfetch: unsupported URL artifact %q (expected .zip, .tar.gz, .tgz, or LiteRT shared library)", base)
	}
}

func fetchFromURL(ctx context.Context, rawURL string, c *config) (string, error) {
	if len(c.vendors) > 0 {
		return "", fmt.Errorf("libfetch: WithVendor is only supported for GCS releases, not custom URL %q", rawURL)
	}
	kind, baseName, err := classifyURLArtifact(rawURL)
	if err != nil {
		return "", err
	}
	if c.dir == "" {
		d, dirErr := DefaultDirForURL(rawURL, c.platform)
		if dirErr != nil {
			return "", dirErr
		}
		c.dir = d
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return "", ctxErr
	}
	if mkErr := os.MkdirAll(c.dir, 0o755); mkErr != nil {
		return "", fmt.Errorf("libfetch: mkdir %q: %w", c.dir, mkErr)
	}
	unlock, err := lockDir(ctx, c.dir)
	if err != nil {
		return "", err
	}
	defer unlock()

	if urlCacheValid(c.dir, rawURL, c.sha256Sum) {
		c.logf("%s: up to date", baseName)
		if shouldIncludeDXC(c) && !dxcFilesPresent(c.dir) {
			if dxcErr := fetchDXC(ctx, c); dxcErr != nil {
				return "", dxcErr
			}
		}
		return c.dir, nil
	}

	c.logf("%s: downloading %s", baseName, rawURL)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return "", err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("libfetch: GET %s: %w", rawURL, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("libfetch: GET %s: %s", rawURL, resp.Status)
	}

	var wantSHA []byte
	if c.sha256Sum != "" {
		wantSHA, _ = hex.DecodeString(c.sha256Sum)
	}

	var manifest strings.Builder
	fmt.Fprintf(&manifest, "url=%s\n", rawURL)

	switch kind {
	case urlKindSharedLib:
		dst := filepath.Join(c.dir, baseName)
		sum, wErr := streamToAtomicFile(c.dir, dst, resp.Body, sha256.New(), wantSHA, 0o755)
		if wErr != nil {
			return "", fmt.Errorf("libfetch: %s: %w", baseName, wErr)
		}
		sumHex := hex.EncodeToString(sum)
		fmt.Fprintf(&manifest, "source_sha256=%s\n", sumHex)
		fmt.Fprintf(&manifest, "file:%s=%s\n", baseName, sumHex)

	case urlKindZip, urlKindTarGz:
		tmpFile, tmpErr := os.CreateTemp(c.dir, ".litert-archive-*.tmp")
		if tmpErr != nil {
			return "", fmt.Errorf("libfetch: archive temp file: %w", tmpErr)
		}
		tmpPath := tmpFile.Name()
		defer func() { _ = os.Remove(tmpPath) }()

		h := sha256.New()
		if _, cpErr := io.Copy(io.MultiWriter(tmpFile, h), resp.Body); cpErr != nil {
			_ = tmpFile.Close()
			return "", fmt.Errorf("libfetch: stream archive: %w", cpErr)
		}
		if closeErr := tmpFile.Close(); closeErr != nil {
			return "", fmt.Errorf("libfetch: close archive temp: %w", closeErr)
		}
		gotSum := h.Sum(nil)
		if len(wantSHA) > 0 && !bytes.Equal(gotSum, wantSHA) {
			return "", fmt.Errorf("libfetch: %s: sha256 mismatch", baseName)
		}
		fmt.Fprintf(&manifest, "source_sha256=%s\n", hex.EncodeToString(gotSum))

		var extracted map[string]string
		if kind == urlKindZip {
			extracted, err = extractZipLibs(c.dir, tmpPath)
		} else {
			extracted, err = extractTarGzLibs(c.dir, tmpPath)
		}
		if err != nil {
			return "", err
		}
		if len(extracted) == 0 {
			return "", fmt.Errorf("libfetch: archive %q contains no LiteRT shared libraries", baseName)
		}
		for name, fSum := range extracted {
			fmt.Fprintf(&manifest, "file:%s=%s\n", name, fSum)
		}
	}

	manifestPath := filepath.Join(c.dir, urlManifestName)
	if _, err := streamToAtomicFile(c.dir, manifestPath, strings.NewReader(manifest.String()), sha256.New(), nil, 0o644); err != nil {
		return "", fmt.Errorf("libfetch: url manifest: %w", err)
	}

	if shouldIncludeDXC(c) && !dxcFilesPresent(c.dir) {
		if dxcErr := fetchDXC(ctx, c); dxcErr != nil {
			return "", dxcErr
		}
	}
	return c.dir, nil
}

func extractZipLibs(dstDir, zipPath string) (map[string]string, error) {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return nil, fmt.Errorf("libfetch: open zip: %w", err)
	}
	defer func() { _ = zr.Close() }()

	extracted := make(map[string]string)
	for _, f := range zr.File {
		if f.FileInfo().IsDir() || !f.Mode().IsRegular() {
			continue
		}
		base := safeArchiveBaseName(f.Name)
		if base == "" || !isArchiveExtractableLib(base) {
			continue
		}
		rc, openErr := f.Open()
		if openErr != nil {
			return nil, fmt.Errorf("libfetch: zip open %s: %w", f.Name, openErr)
		}
		sum, cpErr := streamToAtomicFile(dstDir, filepath.Join(dstDir, base), io.LimitReader(rc, maxArchiveFileBytes+1), sha256.New(), nil, 0o755)
		_ = rc.Close()
		if cpErr != nil {
			return nil, fmt.Errorf("libfetch: zip extract %s: %w", base, cpErr)
		}
		if fi, statErr := os.Stat(filepath.Join(dstDir, base)); statErr == nil && fi.Size() > maxArchiveFileBytes {
			_ = os.Remove(filepath.Join(dstDir, base))
			return nil, fmt.Errorf("libfetch: zip entry %s exceeds maximum size", base)
		}
		extracted[base] = hex.EncodeToString(sum)
	}
	return extracted, nil
}

func extractTarGzLibs(dstDir, tgzPath string) (map[string]string, error) {
	f, err := os.Open(tgzPath)
	if err != nil {
		return nil, fmt.Errorf("libfetch: open tar.gz: %w", err)
	}
	defer func() { _ = f.Close() }()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, fmt.Errorf("libfetch: gzip reader: %w", err)
	}
	defer func() { _ = gz.Close() }()

	tr := tar.NewReader(gz)
	extracted := make(map[string]string)
	for {
		hdr, nextErr := tr.Next()
		if errors.Is(nextErr, io.EOF) {
			break
		}
		if nextErr != nil {
			return nil, fmt.Errorf("libfetch: read tar.gz: %w", nextErr)
		}
		if hdr.Typeflag != tar.TypeReg {
			continue
		}
		if hdr.Size > maxArchiveFileBytes {
			return nil, fmt.Errorf("libfetch: tar entry %s exceeds maximum size", hdr.Name)
		}
		base := safeArchiveBaseName(hdr.Name)
		if base == "" || !isArchiveExtractableLib(base) {
			continue
		}
		sum, cpErr := streamToAtomicFile(dstDir, filepath.Join(dstDir, base), io.LimitReader(tr, maxArchiveFileBytes), sha256.New(), nil, 0o755)
		if cpErr != nil {
			return nil, fmt.Errorf("libfetch: tar extract %s: %w", base, cpErr)
		}
		extracted[base] = hex.EncodeToString(sum)
	}
	return extracted, nil
}

func safeArchiveBaseName(entryName string) string {
	clean := strings.ReplaceAll(entryName, `\`, "/")
	for seg := range strings.SplitSeq(clean, "/") {
		if seg == ".." {
			return ""
		}
	}
	base := path.Base(clean)
	if base == "" || base == "." || base == ".." || base == "/" || strings.ContainsAny(base, `/\`) {
		return ""
	}
	return base
}

func isArchiveExtractableLib(name string) bool {
	if isSharedLib(name) {
		return true
	}
	lower := strings.ToLower(name)
	return lower == "dxcompiler.dll" || lower == "dxil.dll"
}

func urlCacheValid(dir, expectedURL, expectedSHA string) bool {
	data, err := os.ReadFile(filepath.Join(dir, urlManifestName))
	if err != nil {
		return false
	}
	var gotURL, gotSourceSHA string
	files := make(map[string]string)
	for line := range strings.SplitSeq(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			return false
		}
		switch {
		case k == "url":
			gotURL = v
		case k == "source_sha256":
			gotSourceSHA = v
		case strings.HasPrefix(k, "file:"):
			files[strings.TrimPrefix(k, "file:")] = v
		}
	}
	if gotURL != expectedURL || len(files) == 0 {
		return false
	}
	if expectedSHA != "" && !strings.EqualFold(gotSourceSHA, expectedSHA) {
		return false
	}
	for name, wantHex := range files {
		wantBytes, decErr := hex.DecodeString(wantHex)
		if decErr != nil {
			return false
		}
		match, matchErr := fileSHA256Matches(filepath.Join(dir, name), wantBytes)
		if matchErr != nil || !match {
			return false
		}
	}
	return true
}

func isHTTPURL(s string) bool {
	return strings.HasPrefix(s, "http://") || strings.HasPrefix(s, "https://")
}

func validateVersionSegment(version string) error {
	if version == "" || version == "." || version == ".." || strings.ContainsAny(version, `/\ `) || strings.Contains(version, "..") {
		return fmt.Errorf("libfetch: invalid release version %q", version)
	}
	return nil
}

func validateSHA256Hex(s string) error {
	raw, err := hex.DecodeString(s)
	if err != nil || len(raw) != sha256.Size {
		return fmt.Errorf("libfetch: invalid SHA-256 checksum %q", s)
	}
	return nil
}

type artifactKind int

const (
	artifactOther artifactKind = iota
	artifactCore
	artifactGPU
	artifactVendor
)

var vendorLibPrefixes = []string{
	"liblitertcompilerplugin_",
	"litertcompilerplugin_",
	"liblitertdispatch_",
	"litertdispatch_",
}

func classifyArtifact(name string) (artifactKind, Vendor) {
	if !isSharedLib(name) {
		return artifactOther, ""
	}
	lower := strings.ToLower(name)
	for _, pfx := range vendorLibPrefixes {
		if !strings.HasPrefix(lower, pfx) {
			continue
		}
		rest := stripSharedLibExt(strings.TrimPrefix(lower, pfx))
		token := strings.ReplaceAll(strings.ReplaceAll(rest, "_", ""), "-", "")
		switch token {
		case "applecoreai":
			return artifactVendor, VendorAppleCoreAI
		case "intelopenvino":
			return artifactVendor, VendorIntelOpenVINO
		case "qualcomm":
			return artifactVendor, VendorQualcomm
		case "nvidia":
			return artifactVendor, VendorNvidia
		case "mediatek":
			return artifactVendor, VendorMediaTek
		case "googletensor":
			return artifactVendor, VendorGoogleTensor
		default:
			return artifactVendor, ""
		}
	}
	if strings.Contains(lower, "accelerator") {
		return artifactGPU, ""
	}
	return artifactCore, ""
}

func stripSharedLibExt(lowerName string) string {
	if before, _, ok := strings.Cut(lowerName, ".so."); ok {
		return before
	}
	for _, ext := range []string{".so", ".dylib", ".dll"} {
		if before, ok := strings.CutSuffix(lowerName, ext); ok {
			return before
		}
	}
	return lowerName
}

// isSharedLib matches LiteRT shared libraries across platforms, including .so
// files published under Windows prefixes (such as NVIDIA TensorRT-RTX plugins).
func isSharedLib(name string) bool {
	if !strings.HasPrefix(name, "libLiteRt") && !strings.HasPrefix(name, "LiteRt") {
		return false
	}
	ext := filepath.Ext(name)
	return ext == ".so" || ext == ".dylib" || ext == ".dll" || strings.Contains(name, ".so.")
}

func mainLibFilename(platform string) string {
	switch {
	case strings.HasPrefix(platform, "windows_"):
		return "libLiteRt.dll"
	case strings.HasPrefix(platform, "macos_"):
		return "libLiteRt.dylib"
	default:
		return "libLiteRt.so"
	}
}

func cachedReleaseReady(c *config, explicitVendors []Vendor, allVendors bool) bool {
	mainPath := filepath.Join(c.dir, mainLibFilename(c.platform))
	fi, err := os.Stat(mainPath)
	if err != nil || fi.IsDir() || fi.Size() <= 0 {
		return false
	}
	if shouldIncludeDXC(c) && !dxcCacheValid(c.dir, c.dxcSHA256, []string{"dxcompiler.dll", "dxil.dll"}) {
		return false
	}
	if !c.gpuSupport && !allVendors && len(explicitVendors) == 0 {
		return true
	}

	entries, err := os.ReadDir(c.dir)
	if err != nil {
		return false
	}
	hasGPU := false
	hasAnyVendor := false
	haveVendors := make(map[Vendor]bool, len(explicitVendors))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, infoErr := entry.Info()
		if infoErr != nil || info.Size() <= 0 {
			continue
		}
		kind, vendor := classifyArtifact(entry.Name())
		switch kind {
		case artifactGPU:
			hasGPU = true
		case artifactVendor:
			hasAnyVendor = true
			if vendor != "" {
				haveVendors[vendor] = true
			}
		}
	}
	if c.gpuSupport && !hasGPU {
		return false
	}
	if allVendors && !hasAnyVendor {
		return false
	}
	for _, v := range explicitVendors {
		if !haveVendors[v] {
			return false
		}
	}
	return true
}

func dxcFilesPresent(dir string) bool {
	for _, n := range []string{"dxcompiler.dll", "dxil.dll"} {
		fi, err := os.Stat(filepath.Join(dir, n))
		if err != nil || fi.IsDir() || fi.Size() <= 0 {
			return false
		}
	}
	return true
}

type httpStatusError struct {
	url    string
	status string
	code   int
}

func (e *httpStatusError) Error() string {
	return fmt.Sprintf("libfetch: GET %s: %s", e.url, e.status)
}

func isUnreachableError(err error) bool {
	if err == nil {
		return false
	}
	if _, ok := errors.AsType[*httpStatusError](err); ok {
		return false
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	var urlErr *url.Error
	return errors.As(err, &urlErr)
}

type bucketObject struct {
	Name    string `json:"name"`
	Size    string `json:"size"`
	MD5Hash string `json:"md5Hash"`
}

func listRelease(ctx context.Context, c *config, prefix string) ([]bucketObject, error) {
	baseURL := strings.TrimRight(c.storageAPIBase, "/") + "/storage/v1/b/litert/o"
	var all []bucketObject
	pageToken := ""
	for {
		q := url.Values{
			"prefix":    {prefix},
			"delimiter": {"/"},
		}
		if pageToken != "" {
			q.Set("pageToken", pageToken)
		}
		listURL := baseURL + "?" + q.Encode()
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, listURL, nil)
		if err != nil {
			return nil, err
		}
		resp, err := c.client.Do(req)
		if err != nil {
			return nil, fmt.Errorf("libfetch: list %s: %w", listURL, err)
		}

		body, readErr := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return nil, &httpStatusError{url: listURL, status: resp.Status, code: resp.StatusCode}
		}
		if readErr != nil {
			return nil, fmt.Errorf("libfetch: read listing: %w", readErr)
		}
		var listing struct {
			Items         []bucketObject `json:"items"`
			NextPageToken string         `json:"nextPageToken"`
		}
		if err := json.Unmarshal(body, &listing); err != nil {
			return nil, fmt.Errorf("libfetch: decode listing: %w", err)
		}
		all = append(all, listing.Items...)
		if listing.NextPageToken == "" {
			break
		}
		pageToken = listing.NextPageToken
	}
	if len(all) == 0 {
		return nil, fmt.Errorf("libfetch: no artifacts under %s", prefix)
	}
	return all, nil
}

func fetchObject(ctx context.Context, c *config, name string, f bucketObject) error {
	want, err := base64.StdEncoding.DecodeString(f.MD5Hash)
	if err != nil {
		return fmt.Errorf("libfetch: %s: decode md5: %w", name, err)
	}
	if len(want) != md5.Size {
		return fmt.Errorf("libfetch: %s: invalid md5 length %d", name, len(want))
	}
	dst := filepath.Join(c.dir, name)
	if ok, matchErr := fileMD5Matches(dst, want); matchErr == nil && ok {
		c.logf("%s: up to date", name)
		return nil
	}

	c.logf("%s: downloading", name)
	objURL := strings.TrimRight(c.bucketBaseURL, "/") + "/" + strings.TrimLeft(f.Name, "/")
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, objURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("libfetch: GET %s: %w", objURL, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return &httpStatusError{url: objURL, status: resp.Status, code: resp.StatusCode}
	}

	if _, err := streamToAtomicFile(c.dir, dst, resp.Body, md5.New(), want, 0o755); err != nil {
		return fmt.Errorf("libfetch: %s: %w", name, err)
	}
	return nil
}

func fetchDXC(ctx context.Context, c *config) error {
	need := []string{"dxcompiler.dll", "dxil.dll"}
	if dxcCacheValid(c.dir, c.dxcSHA256, need) {
		c.logf("dxc: up to date")
		return nil
	}

	c.logf("dxc: downloading %s", c.dxcURL)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.dxcURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("libfetch: dxc GET: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("libfetch: dxc GET %s: %s", c.dxcURL, resp.Status)
	}

	tmpZip, err := os.CreateTemp(c.dir, ".dxc-*.zip")
	if err != nil {
		return fmt.Errorf("libfetch: dxc temp file: %w", err)
	}
	tmpZipPath := tmpZip.Name()
	defer func() { _ = os.Remove(tmpZipPath) }()

	h := sha256.New()
	if _, copyErr := io.Copy(io.MultiWriter(tmpZip, h), resp.Body); copyErr != nil {
		_ = tmpZip.Close()
		return fmt.Errorf("libfetch: dxc stream: %w", copyErr)
	}
	if closeErr := tmpZip.Close(); closeErr != nil {
		return fmt.Errorf("libfetch: dxc close temp: %w", closeErr)
	}
	if hex.EncodeToString(h.Sum(nil)) != strings.ToLower(c.dxcSHA256) {
		return fmt.Errorf("libfetch: dxc archive sha256 mismatch")
	}

	zr, err := zip.OpenReader(tmpZipPath)
	if err != nil {
		return fmt.Errorf("libfetch: dxc open zip: %w", err)
	}
	defer func() { _ = zr.Close() }()

	var manifest strings.Builder
	fmt.Fprintf(&manifest, "archive=%s\n", strings.ToLower(c.dxcSHA256))
	for _, n := range need {
		entry := "bin/x64/" + n
		rc, err := zr.Open(entry)
		if err != nil {
			return fmt.Errorf("libfetch: dxc missing %s: %w", entry, err)
		}
		dst := filepath.Join(c.dir, n)
		dllSum, copyErr := streamToAtomicFile(c.dir, dst, rc, sha256.New(), nil, 0o755)
		_ = rc.Close()
		if copyErr != nil {
			return fmt.Errorf("libfetch: dxc extract %s: %w", n, copyErr)
		}
		fmt.Fprintf(&manifest, "%s=%s\n", n, hex.EncodeToString(dllSum))
	}

	manifestPath := filepath.Join(c.dir, dxcManifestName)
	if _, err := streamToAtomicFile(c.dir, manifestPath, strings.NewReader(manifest.String()), sha256.New(), nil, 0o644); err != nil {
		return fmt.Errorf("libfetch: dxc manifest: %w", err)
	}
	return nil
}

func dxcCacheValid(dir, expectedArchiveSHA string, files []string) bool {
	data, err := os.ReadFile(filepath.Join(dir, dxcManifestName))
	if err != nil {
		return false
	}
	wantHashes := make(map[string]string, len(files)+1)
	for line := range strings.SplitSeq(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			return false
		}
		wantHashes[k] = v
	}
	if wantHashes["archive"] != strings.ToLower(expectedArchiveSHA) {
		return false
	}
	for _, f := range files {
		wantHex, ok := wantHashes[f]
		if !ok {
			return false
		}
		wantBytes, err := hex.DecodeString(wantHex)
		if err != nil {
			return false
		}
		match, err := fileSHA256Matches(filepath.Join(dir, f), wantBytes)
		if err != nil || !match {
			return false
		}
	}
	return true
}

func fileMD5Matches(path string, want []byte) (bool, error) {
	return fileHashMatches(path, md5.New(), want)
}

func fileSHA256Matches(path string, want []byte) (bool, error) {
	return fileHashMatches(path, sha256.New(), want)
}

func fileHashMatches(path string, h hash.Hash, want []byte) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer func() { _ = f.Close() }()

	if _, err := io.Copy(h, f); err != nil {
		return false, err
	}
	return bytes.Equal(h.Sum(nil), want), nil
}

func streamToAtomicFile(dir, dst string, src io.Reader, h hash.Hash, expectedSum []byte, mode os.FileMode) ([]byte, error) {
	tmp, err := os.CreateTemp(dir, ".litert-fetch-*.tmp")
	if err != nil {
		return nil, err
	}
	tmpPath := tmp.Name()
	renamed := false
	defer func() {
		if !renamed {
			_ = os.Remove(tmpPath)
		}
	}()

	if _, err := io.Copy(io.MultiWriter(tmp, h), src); err != nil {
		_ = tmp.Close()
		return nil, err
	}
	if err := tmp.Chmod(mode); err != nil && runtime.GOOS != "windows" {
		_ = tmp.Close()
		return nil, err
	}
	if err := tmp.Close(); err != nil {
		return nil, err
	}
	sum := h.Sum(nil)
	if len(expectedSum) > 0 && !bytes.Equal(sum, expectedSum) {
		return nil, fmt.Errorf("checksum mismatch")
	}
	if err := os.Rename(tmpPath, dst); err != nil {
		return nil, err
	}
	renamed = true
	return sum, nil
}
