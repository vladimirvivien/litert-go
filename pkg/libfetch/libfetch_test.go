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
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func TestPlatformAndDefaultDirs(t *testing.T) {
	p, err := Platform()
	if err != nil {
		t.Skipf("unsupported host: %v", err)
	}
	switch p {
	case "windows_x86_64", "windows_arm64", "linux_x86_64", "linux_arm64", "macos_arm64", "android_arm64":
	default:
		t.Fatalf("unexpected platform %q", p)
	}

	if _, emptyErr := DefaultDirFor("", p); emptyErr == nil {
		t.Fatal("expected error for empty version in DefaultDirFor")
	}
	dir, err := DefaultDirFor(LatestVersion, "")
	if err != nil {
		t.Fatalf("DefaultDirFor: %v", err)
	}
	if filepath.Base(dir) != p || !strings.Contains(dir, LatestVersion) {
		t.Fatalf("DefaultDirFor = %q, want platform %q and version %q", dir, p, LatestVersion)
	}

	urlDir, err := DefaultDirForURL("https://example.com/litert.tar.gz", p)
	if err != nil {
		t.Fatalf("DefaultDirForURL: %v", err)
	}
	if filepath.Base(urlDir) != p {
		t.Fatalf("DefaultDirForURL %q does not end with %q", urlDir, p)
	}
	if _, err := DefaultDirForURL("not-a-url", p); err == nil {
		t.Fatal("expected error for non-HTTP URL in DefaultDirForURL")
	}
}

func TestFetchValidationErrors(t *testing.T) {
	if _, err := Fetch(context.Background(), ""); err == nil {
		t.Fatal("expected error for empty versionOrURL")
	}
	if _, err := Fetch(context.Background(), "../bad"); err == nil {
		t.Fatal("expected error for traversal version")
	}
	if _, err := Fetch(context.Background(), "2.5.0", WithSHA256(strings.Repeat("a", 64))); err == nil {
		t.Fatal("expected error when passing WithSHA256 for GCS version")
	}
	if _, err := Fetch(context.Background(), "2.5.0", WithVendor(Vendor("bogus"))); err == nil {
		t.Fatal("expected error for unknown vendor")
	}
	if _, err := Fetch(context.Background(), "2.5.0", WithVendor("")); err == nil {
		t.Fatal("expected error for empty vendor")
	}
	if _, err := Fetch(context.Background(), "https://example.com/libLiteRt.so", WithVendor(VendorNvidia)); err == nil {
		t.Fatal("expected error when passing WithVendor for custom URL")
	}
	if _, err := Fetch(context.Background(), "https://example.com/libLiteRt.so", WithSHA256("not-hex")); err == nil {
		t.Fatal("expected error for invalid SHA-256 hex")
	}
	if _, err := Fetch(context.Background(), "https://example.com/readme.txt"); err == nil {
		t.Fatal("expected error for unsupported custom URL artifact")
	}
}

func TestParseVendor(t *testing.T) {
	tests := []struct {
		in      string
		want    Vendor
		wantErr bool
	}{
		{"apple_coreai", VendorAppleCoreAI, false},
		{"AppleCoreAI", VendorAppleCoreAI, false},
		{"apple-coreai", VendorAppleCoreAI, false},
		{"intel_openvino", VendorIntelOpenVINO, false},
		{"IntelOpenvino", VendorIntelOpenVINO, false},
		{"intel", VendorIntelOpenVINO, false},
		{"openvino", VendorIntelOpenVINO, false},
		{"qualcomm", VendorQualcomm, false},
		{"qnn", VendorQualcomm, false},
		{"nvidia", VendorNvidia, false},
		{"tensorrt", VendorNvidia, false},
		{"tensorrt-rtx", VendorNvidia, false},
		{"mediatek", VendorMediaTek, false},
		{"mtk", VendorMediaTek, false},
		{"google_tensor", VendorGoogleTensor, false},
		{"google-tensor", VendorGoogleTensor, false},
		{"GoogleTensor", VendorGoogleTensor, false},
		{"all", VendorAll, false},
		{" ALL ", VendorAll, false},
		{"", "", true},
		{"   ", "", true},
		{"unknown", "", true},
	}
	for _, tc := range tests {
		got, err := ParseVendor(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Errorf("ParseVendor(%q) expected error, got %q", tc.in, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("ParseVendor(%q) unexpected error: %v", tc.in, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ParseVendor(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestClassifyArtifact(t *testing.T) {
	tests := []struct {
		name       string
		wantKind   artifactKind
		wantVendor Vendor
	}{
		// Core runtime
		{"libLiteRt.so", artifactCore, ""},
		{"libLiteRt.so.1", artifactCore, ""},
		{"libLiteRt.dylib", artifactCore, ""},
		{"libLiteRt.dll", artifactCore, ""},
		// GPU accelerators
		{"libLiteRtWebGpuAccelerator.so", artifactGPU, ""},
		{"libLiteRtWebGpuAccelerator.dll", artifactGPU, ""},
		{"libLiteRtMetalAccelerator.dylib", artifactGPU, ""},
		{"libLiteRtClGlAccelerator.so", artifactGPU, ""},
		// Vendor NPU plugins across LiteRT 2.5.0 GCS prefixes
		{"libLiteRtDispatch_AppleCoreAI.dylib", artifactVendor, VendorAppleCoreAI},
		{"libLiteRtCompilerPlugin_IntelOpenvino.so", artifactVendor, VendorIntelOpenVINO},
		{"libLiteRtDispatch_IntelOpenvino.so", artifactVendor, VendorIntelOpenVINO},
		{"LiteRtCompilerPlugin_IntelOpenvino.dll", artifactVendor, VendorIntelOpenVINO},
		{"LiteRtDispatch_IntelOpenvino.dll", artifactVendor, VendorIntelOpenVINO},
		{"libLiteRtCompilerPlugin_Qualcomm.so", artifactVendor, VendorQualcomm},
		{"libLiteRtDispatch_Qualcomm.so", artifactVendor, VendorQualcomm},
		{"LiteRtCompilerPlugin_Qualcomm.dll", artifactVendor, VendorQualcomm},
		{"LiteRtDispatch_Qualcomm.dll", artifactVendor, VendorQualcomm},
		{"libLiteRtCompilerPlugin_Nvidia.so", artifactVendor, VendorNvidia},
		{"libLiteRtDispatch_Nvidia.so", artifactVendor, VendorNvidia},
		{"libLiteRtCompilerPlugin_MediaTek.so", artifactVendor, VendorMediaTek},
		{"libLiteRtDispatch_MediaTek.so", artifactVendor, VendorMediaTek},
		{"libLiteRtCompilerPlugin_google_tensor.so", artifactVendor, VendorGoogleTensor},
		{"libLiteRtDispatch_GoogleTensor.so", artifactVendor, VendorGoogleTensor},
		{"libLiteRtDispatch_FutureVendor.so", artifactVendor, ""},
		// Non-library entries
		{"benchmark_model.exe", artifactOther, ""},
		{"run_model", artifactOther, ""},
		{"litert_nvidia_windows.zip", artifactOther, ""},
		{"other.dll", artifactOther, ""},
	}
	for _, tc := range tests {
		gotKind, gotVendor := classifyArtifact(tc.name)
		if gotKind != tc.wantKind || gotVendor != tc.wantVendor {
			t.Errorf("classifyArtifact(%q) = (%v, %q), want (%v, %q)", tc.name, gotKind, gotVendor, tc.wantKind, tc.wantVendor)
		}
	}
}

func TestIsSharedLibFilter(t *testing.T) {
	tests := []struct {
		name string
		want bool
	}{
		{"libLiteRt.so", true},
		{"libLiteRt.so.1", true},
		{"libLiteRt.dylib", true},
		{"libLiteRt.dll", true},
		{"libLiteRtWebGpuAccelerator.so", true},
		{"LiteRtCompilerPlugin_IntelOpenvino.dll", true},
		{"benchmark_model.exe", false},
		{"run_model", false},
		{"other.dll", false},
	}
	for _, tc := range tests {
		if got := isSharedLib(tc.name); got != tc.want {
			t.Errorf("isSharedLib(%q) = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func buildTestDXCZip(t *testing.T, compilerData, dxilData []byte) ([]byte, string) {
	t.Helper()
	return buildTestZip(t, map[string][]byte{
		"bin/x64/dxcompiler.dll": compilerData,
		"bin/x64/dxil.dll":       dxilData,
	})
}

func buildTestZip(t *testing.T, files map[string][]byte) ([]byte, string) {
	t.Helper()
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	for name, content := range files {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write(content); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	return buf.Bytes(), hex.EncodeToString(sum[:])
}

func buildTestTarGz(t *testing.T, files map[string][]byte) ([]byte, string) {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gz)
	for name, content := range files {
		hdr := &tar.Header{
			Name:     name,
			Mode:     0o755,
			Size:     int64(len(content)),
			Typeflag: tar.TypeReg,
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatal(err)
		}
		if _, err := tw.Write(content); err != nil {
			t.Fatal(err)
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := gz.Close(); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(buf.Bytes())
	return buf.Bytes(), hex.EncodeToString(sum[:])
}

func TestFetchStreamingAndCacheHit(t *testing.T) {
	libBytes := []byte("fake-litert-library")
	pluginBytes := []byte("fake-webgpu-plugin")
	libSum := md5.Sum(libBytes)
	pluginSum := md5.Sum(pluginBytes)
	dxcZip, dxcSHA := buildTestDXCZip(t, []byte("dxc-compiler"), []byte("dxc-il"))

	var libHits atomic.Int32
	var dxcHits atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: "binaries/latest/windows_x86_64/libLiteRt.dll", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
				{Name: "binaries/latest/windows_x86_64/libLiteRtWebGpuAccelerator.dll", MD5Hash: base64.StdEncoding.EncodeToString(pluginSum[:])},
				{Name: "binaries/latest/windows_x86_64/benchmark_model.exe", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
				{Name: "binaries/latest/windows_x86_64/nested/libLiteRtNested.dll", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/latest/windows_x86_64/libLiteRt.dll":
			libHits.Add(1)
			_, _ = w.Write(libBytes)
		case "/binaries/latest/windows_x86_64/libLiteRtWebGpuAccelerator.dll":
			_, _ = w.Write(pluginBytes)
		case "/dxc.zip":
			dxcHits.Add(1)
			_, _ = w.Write(dxcZip)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	dstDir := t.TempDir()
	testOpts := []Option{
		WithPlatform("windows_x86_64"),
		WithDir(dstDir),
		WithHTTPClient(srv.Client()),
		func(c *config) {
			c.bucketBaseURL = srv.URL
			c.storageAPIBase = srv.URL
			c.dxcURL = srv.URL + "/dxc.zip"
			c.dxcSHA256 = dxcSHA
		},
	}

	gotDir, err := Fetch(context.Background(), LatestVersion, testOpts...)
	if err != nil {
		t.Fatalf("first Fetch: %v", err)
	}
	if gotDir != dstDir {
		t.Fatalf("gotDir = %q, want %q", gotDir, dstDir)
	}
	if _, statErr := os.Stat(filepath.Join(dstDir, "benchmark_model.exe")); !os.IsNotExist(statErr) {
		t.Fatal("non-library exe should not have been downloaded")
	}
	if _, statErr := os.Stat(filepath.Join(dstDir, "libLiteRtNested.dll")); !os.IsNotExist(statErr) {
		t.Fatal("nested object should not have been downloaded")
	}

	// Second Fetch should hit local checksum cache without re-downloading.
	if _, err = Fetch(context.Background(), LatestVersion, testOpts...); err != nil {
		t.Fatalf("second Fetch: %v", err)
	}
	if libHits.Load() != 1 || dxcHits.Load() != 1 {
		t.Fatalf("expected 1 download each, got libHits=%d dxcHits=%d", libHits.Load(), dxcHits.Load())
	}

	// Corrupting dxil.dll must trigger re-verification failure and re-download.
	if err = os.WriteFile(filepath.Join(dstDir, "dxil.dll"), []byte("corrupted"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err = Fetch(context.Background(), LatestVersion, testOpts...); err != nil {
		t.Fatalf("recovery Fetch: %v", err)
	}
	if dxcHits.Load() != 2 {
		t.Fatalf("expected DXC re-download after corruption, got dxcHits=%d", dxcHits.Load())
	}
	gotDXIL, err := os.ReadFile(filepath.Join(dstDir, "dxil.dll"))
	if err != nil || string(gotDXIL) != "dxc-il" {
		t.Fatalf("dxil.dll after recovery = %q, err=%v", gotDXIL, err)
	}
}

func TestFetchGCSOfflineFallbackAndFailFast(t *testing.T) {
	libBytes := []byte("cached-litert-so")
	gpuBytes := []byte("cached-webgpu-so")
	libSum := md5.Sum(libBytes)
	gpuSum := md5.Sum(gpuBytes)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: "binaries/latest/linux_x86_64/libLiteRt.so", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
				{Name: "binaries/latest/linux_x86_64/libLiteRtWebGpuAccelerator.so", MD5Hash: base64.StdEncoding.EncodeToString(gpuSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/latest/linux_x86_64/libLiteRt.so":
			_, _ = w.Write(libBytes)
		case "/binaries/latest/linux_x86_64/libLiteRtWebGpuAccelerator.so":
			_, _ = w.Write(gpuBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	srvURL := srv.URL

	cachedDir := t.TempDir()
	opts := []Option{
		WithPlatform("linux_x86_64"),
		WithDir(cachedDir),
		WithHTTPClient(srv.Client()),
		func(c *config) {
			c.bucketBaseURL = srvURL
			c.storageAPIBase = srvURL
		},
	}

	// Populate cache while online.
	if _, err := Fetch(context.Background(), LatestVersion, opts...); err != nil {
		t.Fatalf("initial online Fetch: %v", err)
	}

	// Close server to simulate unreachable GCS.
	srv.Close()

	// Cached target directory must fall back cleanly offline.
	gotDir, err := Fetch(context.Background(), LatestVersion, opts...)
	if err != nil {
		t.Fatalf("offline fallback Fetch failed: %v", err)
	}
	if gotDir != cachedDir {
		t.Fatalf("offline fallback dir = %q, want %q", gotDir, cachedDir)
	}

	// Uncached directory must fail fast when GCS is unreachable.
	emptyDir := t.TempDir()
	_, err = Fetch(context.Background(), LatestVersion,
		WithPlatform("linux_x86_64"),
		WithDir(emptyDir),
		WithHTTPClient(srv.Client()),
		func(c *config) {
			c.bucketBaseURL = srvURL
			c.storageAPIBase = srvURL
		},
	)
	if err == nil {
		t.Fatal("expected fail-fast error for uncached offline directory")
	}

	// HTTP 404 from a reachable server must NOT silently fall back to cache.
	srv404 := httptest.NewServer(http.NotFoundHandler())
	defer srv404.Close()
	_, err = Fetch(context.Background(), "9.9.9",
		WithPlatform("linux_x86_64"),
		WithDir(cachedDir),
		WithHTTPClient(srv404.Client()),
		func(c *config) {
			c.bucketBaseURL = srv404.URL
			c.storageAPIBase = srv404.URL
		},
	)
	if err == nil {
		t.Fatal("expected HTTP 404 error to fail fast without falling back to cache")
	}
}

func TestFetchFromCustomURLFormats(t *testing.T) {
	soBytes := []byte("direct-so-binary")
	soSum := sha256.Sum256(soBytes)
	soSHAHex := hex.EncodeToString(soSum[:])

	zipBytes, zipSHA := buildTestZip(t, map[string][]byte{
		"nested/libLiteRt.dll":        []byte("zip-litert-dll"),
		"nested/dxcompiler.dll":       []byte("zip-dxcompiler"),
		"nested/dxil.dll":             []byte("zip-dxil"),
		"../escape/libLiteRtEvil.dll": []byte("should-not-extract"),
		"nested/unrelated.txt":        []byte("ignored"),
	})
	tgzBytes, tgzSHA := buildTestTarGz(t, map[string][]byte{
		"litert/libLiteRt.so":                  []byte("tgz-litert-so"),
		"litert/libLiteRtWebGpuAccelerator.so": []byte("tgz-webgpu-so"),
		"../escape/libLiteRtEvil.so":           []byte("should-not-extract"),
	})

	var soHits, zipHits, tgzHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/direct/libLiteRt.so":
			soHits.Add(1)
			_, _ = w.Write(soBytes)
		case "/pkg/litert-win.zip":
			zipHits.Add(1)
			_, _ = w.Write(zipBytes)
		case "/pkg/litert-linux.tar.gz":
			tgzHits.Add(1)
			_, _ = w.Write(tgzBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	// 1. Direct shared library URL with SHA-256 + offline cache hit.
	directDir := t.TempDir()
	directURL := srv.URL + "/direct/libLiteRt.so"
	if _, err := Fetch(context.Background(), directURL,
		WithPlatform("linux_x86_64"),
		WithDir(directDir),
		WithSHA256(soSHAHex),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("direct URL Fetch: %v", err)
	}
	if _, err := Fetch(context.Background(), directURL,
		WithPlatform("linux_x86_64"),
		WithDir(directDir),
		WithSHA256(soSHAHex),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("direct URL cached Fetch: %v", err)
	}
	if soHits.Load() != 1 {
		t.Fatalf("expected 1 direct download, got %d", soHits.Load())
	}

	// Wrong SHA-256 must fail and not publish.
	badDir := t.TempDir()
	if _, err := Fetch(context.Background(), directURL,
		WithPlatform("linux_x86_64"),
		WithDir(badDir),
		WithSHA256(strings.Repeat("0", 64)),
		WithHTTPClient(srv.Client()),
	); err == nil {
		t.Fatal("expected SHA-256 mismatch error")
	}

	// 2. Zip archive extraction (including bundled DXC DLLs & traversal rejection).
	zipDir := t.TempDir()
	zipURL := srv.URL + "/pkg/litert-win.zip"
	if _, err := Fetch(context.Background(), zipURL,
		WithPlatform("windows_x86_64"),
		WithDir(zipDir),
		WithSHA256(zipSHA),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("zip URL Fetch: %v", err)
	}
	for _, wantFile := range []string{"libLiteRt.dll", "dxcompiler.dll", "dxil.dll"} {
		if _, err := os.Stat(filepath.Join(zipDir, wantFile)); err != nil {
			t.Fatalf("missing extracted zip file %s: %v", wantFile, err)
		}
	}
	if _, err := os.Stat(filepath.Join(zipDir, "libLiteRtEvil.dll")); !os.IsNotExist(err) {
		t.Fatal("traversal zip entry should not have been extracted")
	}
	if _, err := os.Stat(filepath.Join(zipDir, "unrelated.txt")); !os.IsNotExist(err) {
		t.Fatal("non-library zip entry should not have been extracted")
	}

	// 3. tar.gz archive extraction + cache hit.
	tgzDir := t.TempDir()
	tgzURL := srv.URL + "/pkg/litert-linux.tar.gz"
	if _, err := Fetch(context.Background(), tgzURL,
		WithPlatform("linux_x86_64"),
		WithDir(tgzDir),
		WithSHA256(tgzSHA),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("tar.gz URL Fetch: %v", err)
	}
	if _, err := Fetch(context.Background(), tgzURL,
		WithPlatform("linux_x86_64"),
		WithDir(tgzDir),
		WithSHA256(tgzSHA),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("tar.gz cached Fetch: %v", err)
	}
	if tgzHits.Load() != 1 || zipHits.Load() != 1 {
		t.Fatalf("expected 1 download each, got zipHits=%d tgzHits=%d", zipHits.Load(), tgzHits.Load())
	}
	if _, err := os.Stat(filepath.Join(tgzDir, "libLiteRtWebGpuAccelerator.so")); err != nil {
		t.Fatalf("missing extracted tar.gz accelerator: %v", err)
	}
	if _, err := os.Stat(filepath.Join(tgzDir, "libLiteRtEvil.so")); !os.IsNotExist(err) {
		t.Fatal("traversal tar.gz entry should not have been extracted")
	}
}

func TestFetchMD5MismatchAndCancellation(t *testing.T) {
	wantSum := md5.Sum([]byte("expected"))
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: "binaries/2.4.1/linux_x86_64/libLiteRt.so", MD5Hash: base64.StdEncoding.EncodeToString(wantSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/2.4.1/linux_x86_64/libLiteRt.so":
			_, _ = w.Write([]byte("corrupted-payload"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	dstDir := t.TempDir()
	_, err := Fetch(context.Background(), "2.4.1",
		WithPlatform("linux_x86_64"),
		WithDir(dstDir),
		WithHTTPClient(srv.Client()),
		func(c *config) {
			c.bucketBaseURL = srv.URL
			c.storageAPIBase = srv.URL
		},
	)
	if err == nil {
		t.Fatal("expected md5 mismatch error")
	}
	if _, statErr := os.Stat(filepath.Join(dstDir, "libLiteRt.so")); !os.IsNotExist(statErr) {
		t.Fatal("MD5 mismatch must not publish corrupt file to final destination")
	}

	// Verify WithLogf(nil) does not panic and backslash traversal names are ignored.
	goodBytes := []byte("safe-lib")
	goodSum := md5.Sum(goodBytes)
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: `binaries/2.4.1/linux_x86_64/..\libLiteRtEvil.so`, MD5Hash: base64.StdEncoding.EncodeToString(goodSum[:])},
				{Name: "binaries/2.4.1/linux_x86_64/libLiteRt.so", MD5Hash: base64.StdEncoding.EncodeToString(goodSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/2.4.1/linux_x86_64/libLiteRt.so":
			_, _ = w.Write(goodBytes)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv2.Close()

	safeDir := t.TempDir()
	if _, fetchErr := Fetch(context.Background(), "2.4.1",
		WithPlatform("linux_x86_64"),
		WithDir(safeDir),
		WithLogf(nil),
		WithHTTPClient(srv2.Client()),
		func(c *config) {
			c.bucketBaseURL = srv2.URL
			c.storageAPIBase = srv2.URL
		},
	); fetchErr != nil {
		t.Fatalf("Fetch with WithLogf(nil) & traversal item: %v", fetchErr)
	}
	if _, statErr := os.Stat(filepath.Join(filepath.Dir(safeDir), "libLiteRtEvil.so")); !os.IsNotExist(statErr) {
		t.Fatal("backslash path traversal escaped destination directory")
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = Fetch(ctx, "2.4.1",
		WithPlatform("linux_x86_64"),
		WithDir(dstDir),
		WithHTTPClient(srv.Client()),
		func(c *config) {
			c.bucketBaseURL = srv.URL
			c.storageAPIBase = srv.URL
		},
	)
	if err == nil {
		t.Fatal("expected cancellation error")
	}
}

func TestFetchConcurrentSafety(t *testing.T) {
	libBytes := []byte("concurrent-lib")
	libSum := md5.Sum(libBytes)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: "binaries/2.4.1/linux_x86_64/libLiteRt.so", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/2.4.1/linux_x86_64/libLiteRt.so":
			_, _ = w.Write(libBytes)
		}
	}))
	defer srv.Close()

	dstDir := t.TempDir()
	var wg sync.WaitGroup
	errs := make(chan error, 6)
	for range 6 {
		wg.Go(func() {
			_, err := Fetch(context.Background(), "2.4.1",
				WithPlatform("linux_x86_64"),
				WithDir(dstDir),
				WithHTTPClient(srv.Client()),
				func(c *config) {
					c.bucketBaseURL = srv.URL
					c.storageAPIBase = srv.URL
				},
			)
			errs <- err
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("concurrent Fetch error: %v", err)
		}
	}
}

func makeFakeGCSServer(t *testing.T, version string, fixtures map[string][]string, dxcZip []byte) (*httptest.Server, *sync.Mutex, map[string]int) {
	t.Helper()
	var mu sync.Mutex
	hits := make(map[string]int)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/storage/v1/b/litert/o" {
			prefix := r.URL.Query().Get("prefix")
			plat := strings.TrimSuffix(strings.TrimPrefix(prefix, "binaries/"+version+"/"), "/")
			files := fixtures[plat]
			items := make([]bucketObject, 0, len(files))
			for _, name := range files {
				sum := md5.Sum([]byte(plat + "/" + name))
				items = append(items, bucketObject{
					Name:    prefix + name,
					MD5Hash: base64.StdEncoding.EncodeToString(sum[:]),
				})
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
			return
		}
		if r.URL.Path == "/dxc.zip" {
			mu.Lock()
			hits["dxc.zip"]++
			mu.Unlock()
			_, _ = w.Write(dxcZip)
			return
		}
		rel := strings.TrimPrefix(r.URL.Path, "/binaries/"+version+"/")
		if rel != r.URL.Path {
			mu.Lock()
			hits[rel]++
			mu.Unlock()
			_, _ = w.Write([]byte(rel))
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv, &mu, hits
}

func listRegularFiles(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() {
			out = append(out, e.Name())
		}
	}
	slices.Sort(out)
	return out
}

func TestFetchModularTiersLinuxAndWindows(t *testing.T) {
	const ver = "2.5.0"
	fixtures := map[string][]string{
		"linux_x86_64": {
			"libLiteRt.so",
			"libLiteRtWebGpuAccelerator.so",
			"libLiteRtCompilerPlugin_IntelOpenvino.so",
			"libLiteRtDispatch_IntelOpenvino.so",
			"libLiteRtCompilerPlugin_Nvidia.so",
			"libLiteRtDispatch_Nvidia.so",
			"libLiteRtCompilerPlugin_Qualcomm.so",
			"libLiteRtCompilerPlugin_MediaTek.so",
			"libLiteRtCompilerPlugin_google_tensor.so",
			"libLiteRtDispatch_FutureVendor.so",
			"benchmark_model",
		},
		"windows_x86_64": {
			"libLiteRt.dll",
			"libLiteRtWebGpuAccelerator.dll",
			"LiteRtCompilerPlugin_IntelOpenvino.dll",
			"LiteRtDispatch_IntelOpenvino.dll",
			"libLiteRtCompilerPlugin_Nvidia.so",
			"libLiteRtDispatch_Nvidia.so",
			"benchmark_model.exe",
		},
		"windows_arm64": {
			"libLiteRt.dll",
			"libLiteRtWebGpuAccelerator.dll",
			"LiteRtCompilerPlugin_Qualcomm.dll",
			"LiteRtDispatch_Qualcomm.dll",
			"libLiteRtCompilerPlugin_Nvidia.so",
			"libLiteRtDispatch_Nvidia.so",
		},
		"macos_arm64": {
			"libLiteRt.dylib",
			"libLiteRtMetalAccelerator.dylib",
			"libLiteRtDispatch_AppleCoreAI.dylib",
		},
	}
	dxcZip, dxcSHA := buildTestDXCZip(t, []byte("dxc-compiler"), []byte("dxc-il"))
	srv, mu, hits := makeFakeGCSServer(t, ver, fixtures, dxcZip)

	baseOpts := func(plat, dir string) []Option {
		return []Option{
			WithPlatform(plat),
			WithDir(dir),
			WithHTTPClient(srv.Client()),
			func(c *config) {
				c.bucketBaseURL = srv.URL
				c.storageAPIBase = srv.URL
				c.dxcURL = srv.URL + "/dxc.zip"
				c.dxcSHA256 = dxcSHA
			},
		}
	}

	t.Run("linux default fetches core and gpu only", func(t *testing.T) {
		dir := t.TempDir()
		if _, err := Fetch(context.Background(), ver, baseOpts("linux_x86_64", dir)...); err != nil {
			t.Fatal(err)
		}
		got := listRegularFiles(t, dir)
		want := []string{"libLiteRt.so", "libLiteRtWebGpuAccelerator.so"}
		if !slices.Equal(got, want) {
			t.Fatalf("got files %v, want %v", got, want)
		}
		if runtime.GOOS != "windows" {
			for _, name := range want {
				fi, statErr := os.Stat(filepath.Join(dir, name))
				if statErr != nil {
					t.Fatal(statErr)
				}
				if fi.Mode().Perm()&0o111 == 0 {
					t.Errorf("%s mode = %o, want executable", name, fi.Mode().Perm())
				}
			}
		}
		mu.Lock()
		for k := range hits {
			if strings.Contains(k, "Nvidia") || strings.Contains(k, "Openvino") || strings.Contains(k, "Qualcomm") {
				t.Errorf("unexpected vendor download %q", k)
			}
		}
		mu.Unlock()
	})

	t.Run("windows default fetches core gpu and dxc without nvidia", func(t *testing.T) {
		dir := t.TempDir()
		if _, err := Fetch(context.Background(), ver, baseOpts("windows_x86_64", dir)...); err != nil {
			t.Fatal(err)
		}
		got := listRegularFiles(t, dir)
		want := []string{dxcManifestName, "dxcompiler.dll", "dxil.dll", "libLiteRt.dll", "libLiteRtWebGpuAccelerator.dll"}
		if !slices.Equal(got, want) {
			t.Fatalf("got files %v, want %v", got, want)
		}
	})

	t.Run("windows gpu true with include dxc false skips dxc", func(t *testing.T) {
		dir := t.TempDir()
		opts := append(baseOpts("windows_x86_64", dir), WithGPUSupport(true), WithIncludeDXC(false))
		if _, err := Fetch(context.Background(), ver, opts...); err != nil {
			t.Fatal(err)
		}
		got := listRegularFiles(t, dir)
		want := []string{"libLiteRt.dll", "libLiteRtWebGpuAccelerator.dll"}
		if !slices.Equal(got, want) {
			t.Fatalf("got files %v, want %v", got, want)
		}
	})

	t.Run("gpu false fetches core only across platforms", func(t *testing.T) {
		cases := []struct {
			plat string
			want string
		}{
			{"linux_x86_64", "libLiteRt.so"},
			{"windows_x86_64", "libLiteRt.dll"},
			{"macos_arm64", "libLiteRt.dylib"},
		}
		for _, tc := range cases {
			dir := t.TempDir()
			opts := append(baseOpts(tc.plat, dir), WithGPUSupport(false))
			if _, err := Fetch(context.Background(), ver, opts...); err != nil {
				t.Fatalf("%s: %v", tc.plat, err)
			}
			got := listRegularFiles(t, dir)
			if !slices.Equal(got, []string{tc.want}) {
				t.Fatalf("%s: got %v, want [%s]", tc.plat, got, tc.want)
			}
		}
	})

	t.Run("windows nvidia includes .so vendor plugins", func(t *testing.T) {
		for _, plat := range []string{"windows_x86_64", "windows_arm64"} {
			dir := t.TempDir()
			opts := append(baseOpts(plat, dir), WithIncludeDXC(false), WithVendor(VendorNvidia))
			if _, err := Fetch(context.Background(), ver, opts...); err != nil {
				t.Fatalf("%s: %v", plat, err)
			}
			got := listRegularFiles(t, dir)
			want := []string{
				"libLiteRt.dll",
				"libLiteRtCompilerPlugin_Nvidia.so",
				"libLiteRtDispatch_Nvidia.so",
				"libLiteRtWebGpuAccelerator.dll",
			}
			if !slices.Equal(got, want) {
				t.Fatalf("%s: got %v, want %v", plat, got, want)
			}
		}
	})

	t.Run("linux repeatable vendors and additive cache reuse", func(t *testing.T) {
		dir := t.TempDir()
		if _, err := Fetch(context.Background(), ver, baseOpts("linux_x86_64", dir)...); err != nil {
			t.Fatal(err)
		}
		mu.Lock()
		coreBefore := hits["linux_x86_64/libLiteRt.so"]
		gpuBefore := hits["linux_x86_64/libLiteRtWebGpuAccelerator.so"]
		mu.Unlock()

		opts := append(baseOpts("linux_x86_64", dir),
			WithVendor(VendorIntelOpenVINO),
			WithVendor(VendorGoogleTensor),
			WithVendor(Vendor("openvino")), // duplicate alias should deduplicate cleanly
		)
		if _, err := Fetch(context.Background(), ver, opts...); err != nil {
			t.Fatal(err)
		}
		got := listRegularFiles(t, dir)
		want := []string{
			"libLiteRt.so",
			"libLiteRtCompilerPlugin_IntelOpenvino.so",
			"libLiteRtCompilerPlugin_google_tensor.so",
			"libLiteRtDispatch_IntelOpenvino.so",
			"libLiteRtWebGpuAccelerator.so",
		}
		if !slices.Equal(got, want) {
			t.Fatalf("got %v, want %v", got, want)
		}

		mu.Lock()
		if hits["linux_x86_64/libLiteRt.so"] != coreBefore || hits["linux_x86_64/libLiteRtWebGpuAccelerator.so"] != gpuBefore {
			t.Fatalf("core/gpu unexpectedly re-downloaded on additive vendor fetch")
		}
		mu.Unlock()
	})

	t.Run("vendor all includes unknown future vendor", func(t *testing.T) {
		dir := t.TempDir()
		opts := append(baseOpts("linux_x86_64", dir), WithVendor(VendorAll))
		if _, err := Fetch(context.Background(), ver, opts...); err != nil {
			t.Fatal(err)
		}
		got := listRegularFiles(t, dir)
		if !slices.Contains(got, "libLiteRtDispatch_FutureVendor.so") || !slices.Contains(got, "libLiteRtCompilerPlugin_Nvidia.so") {
			t.Fatalf("VendorAll missing expected plugins: %v", got)
		}
		if slices.Contains(got, "benchmark_model") {
			t.Fatalf("VendorAll should not download non-library executable: %v", got)
		}
	})

	t.Run("unavailable vendor fails fast before downloading anything", func(t *testing.T) {
		for _, plat := range []string{"linux_x86_64", "windows_x86_64"} {
			dir := t.TempDir()
			opts := append(baseOpts(plat, dir), WithVendor(VendorAppleCoreAI))
			if _, err := Fetch(context.Background(), ver, opts...); err == nil {
				t.Fatalf("%s: expected error for unavailable vendor apple_coreai", plat)
			}
			if got := listRegularFiles(t, dir); len(got) != 0 {
				t.Fatalf("%s: expected empty dir on unavailable vendor failure, got %v", plat, got)
			}
		}
	})
}

func TestFetchOfflineCacheReadinessTiers(t *testing.T) {
	const ver = "2.5.0"
	fixtures := map[string][]string{
		"linux_x86_64": {
			"libLiteRt.so",
			"libLiteRtWebGpuAccelerator.so",
			"libLiteRtCompilerPlugin_Nvidia.so",
			"libLiteRtDispatch_Nvidia.so",
			"libLiteRtCompilerPlugin_IntelOpenvino.so",
		},
		"windows_x86_64": {
			"libLiteRt.dll",
			"libLiteRtWebGpuAccelerator.dll",
		},
	}
	dxcZip, dxcSHA := buildTestDXCZip(t, []byte("dxc-compiler"), []byte("dxc-il"))
	srv, _, _ := makeFakeGCSServer(t, ver, fixtures, dxcZip)
	srvURL := srv.URL
	client := srv.Client()

	opts := func(plat, dir string, extra ...Option) []Option {
		o := []Option{
			WithPlatform(plat),
			WithDir(dir),
			WithHTTPClient(client),
			func(c *config) {
				c.bucketBaseURL = srvURL
				c.storageAPIBase = srvURL
				c.dxcURL = srvURL + "/dxc.zip"
				c.dxcSHA256 = dxcSHA
			},
		}
		return append(o, extra...)
	}

	coreGPUDir := t.TempDir()
	coreOnlyDir := t.TempDir()
	vendorDir := t.TempDir()
	winDir := t.TempDir()

	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreGPUDir)...); err != nil {
		t.Fatal(err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreOnlyDir, WithGPUSupport(false))...); err != nil {
		t.Fatal(err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", vendorDir, WithVendor(VendorNvidia))...); err != nil {
		t.Fatal(err)
	}
	if _, err := Fetch(context.Background(), ver, opts("windows_x86_64", winDir)...); err != nil {
		t.Fatal(err)
	}

	// Go offline.
	srv.Close()

	// Core + GPU cache checks.
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreGPUDir)...); err != nil {
		t.Fatalf("offline core+gpu cache hit failed: %v", err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreGPUDir, WithGPUSupport(false))...); err != nil {
		t.Fatalf("offline core-only request against core+gpu cache failed: %v", err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreGPUDir, WithVendor(VendorNvidia))...); err == nil {
		t.Fatal("expected offline error when requested vendor nvidia is missing from cache")
	}

	// Core-only cache checks.
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreOnlyDir, WithGPUSupport(false))...); err != nil {
		t.Fatalf("offline core-only cache hit failed: %v", err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", coreOnlyDir)...); err == nil {
		t.Fatal("expected offline error when default GPU accelerator is missing from core-only cache")
	}

	// Vendor cache checks.
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", vendorDir, WithVendor(VendorNvidia))...); err != nil {
		t.Fatalf("offline matching vendor cache hit failed: %v", err)
	}
	if _, err := Fetch(context.Background(), ver, opts("linux_x86_64", vendorDir, WithVendor(VendorIntelOpenVINO))...); err == nil {
		t.Fatal("expected offline error when different vendor intel_openvino is missing from cache")
	}

	// Windows DXC offline check: corrupting dxil.dll fails with GPU+DXC enabled,
	// succeeds when GPU support is disabled.
	if err := os.WriteFile(filepath.Join(winDir, "dxil.dll"), []byte("corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Fetch(context.Background(), ver, opts("windows_x86_64", winDir)...); err == nil {
		t.Fatal("expected offline error when DXC checksum fails with GPU support enabled")
	}
	if _, err := Fetch(context.Background(), ver, opts("windows_x86_64", winDir, WithGPUSupport(false))...); err != nil {
		t.Fatalf("offline windows core-only request should succeed despite corrupt DXC: %v", err)
	}
}
