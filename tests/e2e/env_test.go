package e2e_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

type modelSpec struct {
	name string
	url  string
}

var (
	modelImageClassifier = modelSpec{
		name: "mobilenet_v1_1.0_224_quantized_1_metadata_1.tflite",
		url:  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/image_classification/android/mobilenet_v1_1.0_224_quantized_1_metadata_1.tflite",
	}
	modelObjectDetector = modelSpec{
		name: "lite-model_efficientdet_lite0_detection_metadata_1.tflite",
		url:  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/object_detection/android/lite-model_efficientdet_lite0_detection_metadata_1.tflite",
	}
	modelAudioYAMNet = modelSpec{
		name: "yamnet.tflite",
		url:  "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite",
	}
	modelImageEmbedder = modelSpec{
		name: "mobilenet_v3_small.tflite",
		url:  "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/latest/mobilenet_v3_small.tflite",
	}
)

var (
	e2eMu        sync.Mutex
	e2eModelsDir string
	e2eLibDir    string
	e2eInitOnce  sync.Once
	e2eInitDir   string
	e2eInitErr   error
	e2eModels    = make(map[string]string)
)

func TestMain(m *testing.M) {
	code := m.Run()
	if err := cleanupE2EWorkspace(); err != nil {
		fmt.Fprintf(os.Stderr, "tests: E2E environment cleanup failed: %v\n", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}

func cleanupE2EWorkspace() error {
	e2eMu.Lock()
	modelsDir := e2eModelsDir
	libDir := e2eLibDir
	e2eModelsDir = ""
	e2eLibDir = ""
	clear(e2eModels)
	e2eMu.Unlock()

	var errs []error
	if modelsDir != "" {
		if err := os.RemoveAll(modelsDir); err != nil {
			errs = append(errs, fmt.Errorf("remove models dir %q: %w", modelsDir, err))
		} else if _, statErr := os.Stat(modelsDir); !errors.Is(statErr, os.ErrNotExist) {
			errs = append(errs, fmt.Errorf("models dir %q still exists after cleanup", modelsDir))
		}
	}
	if libDir != "" {
		// On Windows, loaded DLL handles remain locked until process exit;
		// remove all unlocked files and only fail on non-Windows hosts.
		if err := os.RemoveAll(libDir); err != nil && runtime.GOOS != "windows" {
			errs = append(errs, fmt.Errorf("remove ephemeral lib dir %q: %w", libDir, err))
		}
	}
	return errors.Join(errs...)
}

// requireE2ERuntime ensures the LiteRT native runtime is initialized.
// It uses LITERT_LIB when set, or auto-fetches LiteRT 2.4.1 into an ephemeral
// temporary directory when LITERT_E2E=1. Otherwise the test is skipped so
// offline unit test runs (`go test ./...`) remain fast and self-contained.
func requireE2ERuntime(t *testing.T) string {
	t.Helper()

	envLib := os.Getenv(loader.EnvVar)
	e2eFlag := os.Getenv("LITERT_E2E")
	if envLib == "" && e2eFlag == "" {
		t.Skip("set LITERT_LIB (or LITERT_E2E=1) to run end-to-end integration tests")
	}

	e2eInitOnce.Do(func() {
		dir := envLib
		if dir == "" {
			tmpDir, mkErr := os.MkdirTemp("", "litert-go-e2e-lib-*")
			if mkErr != nil {
				e2eInitErr = fmt.Errorf("create ephemeral lib dir: %w", mkErr)
				return
			}
			e2eMu.Lock()
			e2eLibDir = tmpDir
			e2eMu.Unlock()

			fetchCtx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			defer cancel()

			fetchedDir, fetchErr := libfetch.Fetch(fetchCtx, libfetch.WithDir(tmpDir))
			if fetchErr != nil {
				e2eInitErr = fmt.Errorf("libfetch.Fetch: %w", fetchErr)
				return
			}
			dir = fetchedDir
		}
		if err := litert.Init(dir); err != nil {
			e2eInitErr = fmt.Errorf("litert.Init(%q): %w", dir, err)
			return
		}
		e2eInitDir = dir
	})
	if e2eInitErr != nil {
		t.Fatalf("E2E runtime initialization failed: %v", e2eInitErr)
	}
	return e2eInitDir
}

// assertNoLeakedHandles checks that every native LiteRT handle created during
// the test is closed before the test finishes (active under -tags litertprofile).
func assertNoLeakedHandles(t *testing.T) {
	t.Helper()
	prof := litert.HandleProfile()
	if prof == nil {
		return
	}
	before := prof.Count()
	t.Cleanup(func() {
		if after := prof.Count(); after != before {
			t.Errorf("native handle leak detected: live handles before=%d after=%d", before, after)
		}
	})
}

func repoRoot(t *testing.T) string {
	t.Helper()
	abs, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	return abs
}

func testdataFixture(t *testing.T, name string) string {
	t.Helper()
	p := filepath.Join("..", "..", "testdata", name)
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("missing repository fixture %q: %v", p, err)
	}
	return p
}

// downloadModel fetches an official public .tflite model into the ephemeral
// E2E workspace (cleaned up automatically when tests finish). Network model
// downloads are skipped under `go test -short`.
func downloadModel(t *testing.T, spec modelSpec) string {
	t.Helper()
	if testing.Short() {
		t.Skipf("skipping network model download %q in -short mode", spec.name)
	}

	e2eMu.Lock()
	if existing, ok := e2eModels[spec.name]; ok {
		e2eMu.Unlock()
		return existing
	}
	if e2eModelsDir == "" {
		dir, err := os.MkdirTemp("", "litert-go-e2e-models-*")
		if err != nil {
			e2eMu.Unlock()
			t.Fatalf("create E2E models dir: %v", err)
		}
		e2eModelsDir = dir
	}
	dstDir := e2eModelsDir
	e2eMu.Unlock()

	dstPath := filepath.Join(dstDir, spec.name)
	if err := fetchFileAtomic(t.Context(), spec.url, dstPath); err != nil {
		t.Fatalf("download model %q from %s: %v", spec.name, spec.url, err)
	}

	e2eMu.Lock()
	e2eModels[spec.name] = dstPath
	e2eMu.Unlock()
	return dstPath
}

func fetchFileAtomic(ctx context.Context, rawURL, dstPath string) error {
	dlCtx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()

	req, err := http.NewRequestWithContext(dlCtx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	client := &http.Client{Timeout: 2 * time.Minute}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unexpected HTTP status %s", resp.Status)
	}

	tmp, err := os.CreateTemp(filepath.Dir(dstPath), ".dl-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	success := false
	defer func() {
		if !success {
			_ = os.Remove(tmpPath)
		}
	}()

	written, copyErr := io.Copy(tmp, resp.Body)
	closeErr := tmp.Close()
	if copyErr != nil {
		return copyErr
	}
	if closeErr != nil {
		return closeErr
	}
	if written == 0 {
		return errors.New("downloaded model file is empty")
	}
	if err := os.Rename(tmpPath, dstPath); err != nil {
		return err
	}
	success = true
	return nil
}
