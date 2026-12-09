package modelfetch

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func TestResolveModelIdentifier(t *testing.T) {
	t.Run("huggingface 3-part and nested subpaths", func(t *testing.T) {
		got, err := ResolveModelIdentifier("litert-community/efficientdet-lite0/efficientdet_lite0.tflite")
		if err != nil {
			t.Fatalf("ResolveModelIdentifier: %v", err)
		}
		wantURL := "https://huggingface.co/litert-community/efficientdet-lite0/resolve/main/efficientdet_lite0.tflite"
		if got.URL != wantURL || got.Filename != "efficientdet_lite0.tflite" || !got.IsHuggingFace {
			t.Fatalf("unexpected target: %+v", got)
		}
		wantRel := filepath.Join("hf", "litert-community", "efficientdet-lite0", "efficientdet_lite0.tflite")
		if got.CacheRelPath != wantRel {
			t.Fatalf("CacheRelPath = %q, want %q", got.CacheRelPath, wantRel)
		}

		nested, err := ResolveModelIdentifier("hf:org/repo/sub/dir/model.tflite")
		if err != nil {
			t.Fatalf("nested HF ref: %v", err)
		}
		if nested.URL != "https://huggingface.co/org/repo/resolve/main/sub/dir/model.tflite" {
			t.Fatalf("nested URL = %q", nested.URL)
		}
	})

	t.Run("direct http and https URLs namespace cache without collision", func(t *testing.T) {
		a, err := ResolveModelIdentifier("https://storage.googleapis.com/a/model.tflite")
		if err != nil {
			t.Fatal(err)
		}
		b, err := ResolveModelIdentifier("https://storage.googleapis.com/b/model.tflite")
		if err != nil {
			t.Fatal(err)
		}
		if a.Filename != "model.tflite" || b.Filename != "model.tflite" {
			t.Fatalf("filenames: %q vs %q", a.Filename, b.Filename)
		}
		if a.CacheRelPath == b.CacheRelPath {
			t.Fatalf("expected distinct cache paths for colliding filenames, both got %q", a.CacheRelPath)
		}
		if a.IsHuggingFace {
			t.Fatal("GCS URL should not be marked IsHuggingFace")
		}
	})

	t.Run("rejects invalid references", func(t *testing.T) {
		invalid := []string{
			"",
			"   ",
			"mobilenet.tflite",
			"owner/repo",
			"owner/repo/readme.md",
			"./local/model.tflite",
			"../escape/repo/model.tflite",
			"/abs/path/model.tflite",
			`owner\repo\model.tflite`,
			"owner/repo/../secret/model.tflite",
			"https://",
		}
		for _, bad := range invalid {
			if _, err := ResolveModelIdentifier(bad); err == nil {
				t.Errorf("expected error for invalid identifier %q", bad)
			}
		}
	})
}

func TestFetchCacheCollisionAvoidanceAndOfflineHit(t *testing.T) {
	payloadA := []byte("tflite-model-A")
	payloadB := []byte("tflite-model-B-different")
	sumA := sha256.Sum256(payloadA)
	hexA := hex.EncodeToString(sumA[:])

	var hitsA, hitsB atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org1/repo1/resolve/main/model.tflite":
			hitsA.Add(1)
			_, _ = w.Write(payloadA)
		case "/org2/repo2/resolve/main/model.tflite":
			hitsB.Add(1)
			_, _ = w.Write(payloadB)
		default:
			http.NotFound(w, r)
		}
	}))
	srvURL := srv.URL

	cacheRoot := t.TempDir()
	t.Setenv("LITERT_MODELS_DIR", cacheRoot)

	opt := func(c *config) { c.hfBaseURL = srvURL }
	pathA, err := Fetch(context.Background(), "org1/repo1/model.tflite", WithHTTPClient(srv.Client()), WithSHA256(hexA), opt)
	if err != nil {
		t.Fatalf("Fetch A: %v", err)
	}
	pathB, err := Fetch(context.Background(), "org2/repo2/model.tflite", WithHTTPClient(srv.Client()), opt)
	if err != nil {
		t.Fatalf("Fetch B: %v", err)
	}
	if pathA == pathB {
		t.Fatalf("distinct HF repos collided on cache path %q", pathA)
	}
	gotA, _ := os.ReadFile(pathA)
	gotB, _ := os.ReadFile(pathB)
	if string(gotA) != string(payloadA) || string(gotB) != string(payloadB) {
		t.Fatalf("cached payloads corrupted: A=%q B=%q", gotA, gotB)
	}

	// Shut down server to simulate offline execution.
	srv.Close()

	// Cached model must resolve deterministically offline.
	offlineA, err := Fetch(context.Background(), "org1/repo1/model.tflite", WithHTTPClient(srv.Client()), WithSHA256(hexA), opt)
	if err != nil || offlineA != pathA {
		t.Fatalf("offline cache hit failed: path=%q err=%v", offlineA, err)
	}
	if hitsA.Load() != 1 || hitsB.Load() != 1 {
		t.Fatalf("expected 1 hit each, got A=%d B=%d", hitsA.Load(), hitsB.Load())
	}

	// Uncached model must fail fast offline.
	if _, err := Fetch(context.Background(), "org3/repo3/model.tflite", WithHTTPClient(srv.Client()), opt); err == nil {
		t.Fatal("expected fail-fast error for uncached model when offline")
	}

	// WithSkipIfExists(false) forces remote fetch and fails fast offline.
	if _, err := Fetch(context.Background(), "org1/repo1/model.tflite", WithSkipIfExists(false), WithHTTPClient(srv.Client()), opt); err == nil {
		t.Fatal("expected fail-fast error when WithSkipIfExists(false) offline")
	}
}

func TestFetchRangeResumeProgressAndAuthScoping(t *testing.T) {
	full := []byte("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
	sum := sha256.Sum256(full)
	wantHex := hex.EncodeToString(sum[:])

	var sawHFAuth, sawThirdPartyAuth atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/owner/gated/resolve/main/model.tflite":
			if r.Header.Get("Authorization") == "Bearer secret-hf-token" {
				sawHFAuth.Store(true)
			}
			if rng := r.Header.Get("Range"); rng == "bytes=10-" {
				w.Header().Set("Content-Range", fmt.Sprintf("bytes 10-%d/%d", len(full)-1, len(full)))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(full[10:])
				return
			}
			_, _ = w.Write(full)
		case "/thirdparty/model.tflite":
			if r.Header.Get("Authorization") != "" {
				sawThirdPartyAuth.Store(true)
			}
			_, _ = w.Write(full)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	t.Setenv("HF_TOKEN", "secret-hf-token")

	// Pre-seed a partial .download file to test Range resume.
	dstDir := t.TempDir()
	dest := filepath.Join(dstDir, "model.tflite")
	if err := os.WriteFile(dest+".download", full[:10], 0o644); err != nil {
		t.Fatal(err)
	}

	var progressCalls atomic.Int32
	gotPath, err := Fetch(context.Background(), "owner/gated/model.tflite",
		WithDir(dstDir),
		WithSHA256(wantHex),
		WithHTTPClient(srv.Client()),
		WithProgress(func(downloaded, total int64, pct float64) {
			progressCalls.Add(1)
		}),
		func(c *config) { c.hfBaseURL = srv.URL },
	)
	if err != nil {
		t.Fatalf("resumed Fetch: %v", err)
	}
	if gotPath != dest {
		t.Fatalf("gotPath = %q, want %q", gotPath, dest)
	}
	gotBytes, err := os.ReadFile(gotPath)
	if err != nil || string(gotBytes) != string(full) {
		t.Fatalf("resumed file mismatch: %q, err=%v", gotBytes, err)
	}
	if !sawHFAuth.Load() {
		t.Fatal("expected HF_TOKEN to be attached for Hugging Face download")
	}
	if progressCalls.Load() == 0 {
		t.Fatal("expected progress callback to be invoked")
	}

	// Direct third-party URL must NOT receive HF_TOKEN automatically.
	tpDir := t.TempDir()
	if _, err := Fetch(context.Background(), srv.URL+"/thirdparty/model.tflite",
		WithDir(tpDir),
		WithHTTPClient(srv.Client()),
	); err != nil {
		t.Fatalf("third-party URL Fetch: %v", err)
	}
	if sawThirdPartyAuth.Load() {
		t.Fatal("HF_TOKEN leaked to non-Hugging Face URL")
	}
}

func TestFetchSHA256MismatchAndConcurrency(t *testing.T) {
	payload := []byte("concurrent-model-bytes")
	sum := sha256.Sum256(payload)
	wantHex := hex.EncodeToString(sum[:])

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	// Bad checksum must not publish final file.
	badDir := t.TempDir()
	if _, err := Fetch(context.Background(), srv.URL+"/bad.tflite",
		WithDir(badDir),
		WithSHA256(strings.Repeat("f", 64)),
		WithHTTPClient(srv.Client()),
	); err == nil {
		t.Fatal("expected SHA-256 mismatch error")
	}
	if _, err := os.Stat(filepath.Join(badDir, "bad.tflite")); !os.IsNotExist(err) {
		t.Fatal("corrupt file should not be renamed to destination")
	}

	// Concurrent fetches targeting the same file must serialize safely.
	dstDir := t.TempDir()
	var wg sync.WaitGroup
	errs := make(chan error, 6)
	for range 6 {
		wg.Go(func() {
			_, err := Fetch(context.Background(), srv.URL+"/shared.tflite",
				WithDir(dstDir),
				WithSHA256(wantHex),
				WithHTTPClient(srv.Client()),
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
