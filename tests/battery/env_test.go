package battery_test

import (
	"archive/zip"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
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
	modelMobileBERTQAZIP = modelSpec{
		name: "mobilebert_qa_vocab.zip",
		url:  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/bert_qa/mobilebert_qa_vocab.zip",
	}
	modelMobileNetV1 = modelSpec{
		name: "mobilenet_v1_1.0_224_quantized_1_metadata_1.tflite",
		url:  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/image_classification/android/mobilenet_v1_1.0_224_quantized_1_metadata_1.tflite",
	}
	modelEfficientDetLite0 = modelSpec{
		name: "lite-model_efficientdet_lite0_detection_metadata_1.tflite",
		url:  "https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/object_detection/android/lite-model_efficientdet_lite0_detection_metadata_1.tflite",
	}
)

var (
	batteryMu        sync.Mutex
	batteryModelsDir string
	batteryLibDir    string
	batteryInitOnce  sync.Once
	batteryInitDir   string
	batteryInitErr   error
	batteryFiles     = make(map[string]string)
	batteryZIPDirs   = make(map[string]string)
)

func TestMain(m *testing.M) {
	code := m.Run()
	if err := cleanupBatteryWorkspace(); err != nil {
		fmt.Fprintf(os.Stderr, "tests/battery: environment cleanup failed: %v\n", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}

func cleanupBatteryWorkspace() error {
	batteryMu.Lock()
	modelsDir := batteryModelsDir
	libDir := batteryLibDir
	batteryModelsDir = ""
	batteryLibDir = ""
	clear(batteryFiles)
	clear(batteryZIPDirs)
	batteryMu.Unlock()

	var errs []error
	if modelsDir != "" {
		if err := os.RemoveAll(modelsDir); err != nil {
			errs = append(errs, fmt.Errorf("remove battery models dir %q: %w", modelsDir, err))
		} else if _, statErr := os.Stat(modelsDir); !errors.Is(statErr, os.ErrNotExist) {
			errs = append(errs, fmt.Errorf("battery models dir %q still exists after cleanup", modelsDir))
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

// requireBatteryRuntime initializes the LiteRT native runtime from LITERT_LIB,
// or fetches libfetch.LatestVersion into an ephemeral temporary directory when
// LITERT_BATTERY=1 or LITERT_E2E=1. Offline `go test ./...` runs skip live
// runtime tests cleanly.
func requireBatteryRuntime(t *testing.T) string {
	t.Helper()

	envLib := os.Getenv(loader.EnvVar)
	optIn := os.Getenv("LITERT_BATTERY") != "" || os.Getenv("LITERT_E2E") != ""
	if envLib == "" && !optIn {
		t.Skip("set LITERT_LIB (or LITERT_BATTERY=1 / LITERT_E2E=1) to run live battery tests")
	}

	batteryInitOnce.Do(func() {
		dir := envLib
		if dir == "" {
			tmpDir, mkErr := os.MkdirTemp("", "litert-go-battery-lib-*")
			if mkErr != nil {
				batteryInitErr = fmt.Errorf("create ephemeral lib dir: %w", mkErr)
				return
			}
			batteryMu.Lock()
			batteryLibDir = tmpDir
			batteryMu.Unlock()

			fetchCtx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
			defer cancel()

			fetchedDir, fetchErr := libfetch.Fetch(fetchCtx, libfetch.LatestVersion, libfetch.WithDir(tmpDir))
			if fetchErr != nil {
				batteryInitErr = fmt.Errorf("libfetch.Fetch: %w", fetchErr)
				return
			}
			dir = fetchedDir
		}
		if err := litert.Init(dir); err != nil {
			batteryInitErr = fmt.Errorf("litert.Init(%q): %w", dir, err)
			return
		}
		batteryInitDir = dir
	})
	if batteryInitErr != nil {
		t.Fatalf("battery runtime initialization failed: %v", batteryInitErr)
	}
	return batteryInitDir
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

func ensureBatteryModelsDir(t *testing.T) string {
	t.Helper()
	batteryMu.Lock()
	defer batteryMu.Unlock()
	if batteryModelsDir == "" {
		dir, err := os.MkdirTemp("", "litert-go-battery-models-*")
		if err != nil {
			t.Fatalf("create battery models dir: %v", err)
		}
		batteryModelsDir = dir
	}
	return batteryModelsDir
}

func downloadModel(t *testing.T, spec modelSpec) string {
	t.Helper()
	if testing.Short() {
		t.Skipf("skipping network model download %q in -short mode", spec.name)
	}

	batteryMu.Lock()
	if existing, ok := batteryFiles[spec.name]; ok {
		batteryMu.Unlock()
		return existing
	}
	batteryMu.Unlock()

	dstDir := ensureBatteryModelsDir(t)
	dstPath := filepath.Join(dstDir, spec.name)
	if err := fetchFileAtomic(t.Context(), spec.url, dstPath); err != nil {
		t.Fatalf("download %q from %s: %v", spec.name, spec.url, err)
	}

	batteryMu.Lock()
	batteryFiles[spec.name] = dstPath
	batteryMu.Unlock()
	return dstPath
}

func downloadAndExtractZIP(t *testing.T, spec modelSpec) string {
	t.Helper()
	if testing.Short() {
		t.Skipf("skipping network archive download %q in -short mode", spec.name)
	}

	batteryMu.Lock()
	if existing, ok := batteryZIPDirs[spec.name]; ok {
		batteryMu.Unlock()
		return existing
	}
	batteryMu.Unlock()

	zipPath := downloadModel(t, spec)
	extractDir := filepath.Join(ensureBatteryModelsDir(t), strings.TrimSuffix(spec.name, filepath.Ext(spec.name)))
	if err := extractZIP(zipPath, extractDir); err != nil {
		t.Fatalf("extract %q: %v", spec.name, err)
	}

	batteryMu.Lock()
	batteryZIPDirs[spec.name] = extractDir
	batteryMu.Unlock()
	return extractDir
}

func extractZIP(zipPath, dstDir string) error {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer func() { _ = zr.Close() }()

	if mkErr := os.MkdirAll(dstDir, 0o750); mkErr != nil {
		return mkErr
	}
	cleanDst := filepath.Clean(dstDir) + string(os.PathSeparator)

	for _, f := range zr.File {
		target := filepath.Join(dstDir, f.Name)
		cleanTarget := filepath.Clean(target)
		if !strings.HasPrefix(cleanTarget, cleanDst) && cleanTarget != filepath.Clean(dstDir) {
			return fmt.Errorf("illegal archive entry path %q", f.Name)
		}
		if f.FileInfo().IsDir() {
			if mkErr := os.MkdirAll(cleanTarget, 0o750); mkErr != nil {
				return mkErr
			}
			continue
		}
		if mkErr := os.MkdirAll(filepath.Dir(cleanTarget), 0o750); mkErr != nil {
			return mkErr
		}
		if exErr := extractZIPFile(f, cleanTarget); exErr != nil {
			return exErr
		}
	}
	return nil
}

func extractZIPFile(f *zip.File, dstPath string) error {
	rc, err := f.Open()
	if err != nil {
		return err
	}
	defer func() { _ = rc.Close() }()

	out, err := os.OpenFile(dstPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	const maxEntryBytes = 512 << 20 // 512 MiB safety cap
	_, copyErr := io.Copy(out, io.LimitReader(rc, maxEntryBytes))
	closeErr := out.Close()
	if copyErr != nil {
		return copyErr
	}
	return closeErr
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
		return errors.New("downloaded file is empty")
	}
	if renErr := os.Rename(tmpPath, dstPath); renErr != nil {
		return renErr
	}
	success = true
	return nil
}

func buildExampleBinary(t *testing.T, relPkg string) string {
	t.Helper()
	root := repoRoot(t)
	exeSuffix := ""
	if runtime.GOOS == "windows" {
		exeSuffix = ".exe"
	}
	binPath := filepath.Join(t.TempDir(), filepath.Base(relPkg)+exeSuffix)
	buildCmd := exec.CommandContext(t.Context(), "go", "build", "-o", binPath, "./"+relPkg)
	buildCmd.Dir = root
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build ./%s failed: %v\n%s", relPkg, err, string(out))
	}
	return binPath
}
