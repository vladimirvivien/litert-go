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
	if _, err := Fetch(context.Background(), "2.4.1", WithSHA256(strings.Repeat("a", 64))); err == nil {
		t.Fatal("expected error when passing WithSHA256 for GCS version")
	}
	if _, err := Fetch(context.Background(), "https://example.com/libLiteRt.so", WithSHA256("not-hex")); err == nil {
		t.Fatal("expected error for invalid SHA-256 hex")
	}
	if _, err := Fetch(context.Background(), "https://example.com/readme.txt"); err == nil {
		t.Fatal("expected error for unsupported custom URL artifact")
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
	libSum := md5.Sum(libBytes)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/storage/v1/b/litert/o":
			items := []bucketObject{
				{Name: "binaries/latest/linux_x86_64/libLiteRt.so", MD5Hash: base64.StdEncoding.EncodeToString(libSum[:])},
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"items": items})
		case "/binaries/latest/linux_x86_64/libLiteRt.so":
			_, _ = w.Write(libBytes)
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
