// Package modelfetch resolves, caches, and downloads .tflite model files from
// Hugging Face repositories (owner/repo/.../model.tflite) or direct HTTP(S)
// URLs using only the Go standard library.
package modelfetch

import (
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ProgressFunc receives downloaded bytes, total expected bytes (-1 if unknown),
// and completion percentage in [0, 100] (-1 if unknown).
type ProgressFunc func(downloaded, total int64, pct float64)

type config struct {
	dir          string
	filename     string
	authToken    string
	progress     ProgressFunc
	timeout      time.Duration
	skipIfExists bool
	sha256Sum    string
	httpClient   *http.Client
	hfBaseURL    string
}

// Option configures Fetch.
type Option func(*config)

// WithDir sets an explicit destination directory where the model file is
// stored directly as filepath.Join(dir, filename).
func WithDir(dir string) Option {
	return func(c *config) { c.dir = dir }
}

// WithFilename overrides the destination filename. It must be a plain base
// filename without path separators.
func WithFilename(name string) Option {
	return func(c *config) { c.filename = strings.TrimSpace(name) }
}

// WithAuthToken sets an explicit Bearer authorization token for gated
// repositories or authenticated HTTP endpoints.
func WithAuthToken(token string) Option {
	return func(c *config) { c.authToken = strings.TrimSpace(token) }
}

// WithProgress registers a callback invoked periodically during downloads.
func WithProgress(fn ProgressFunc) Option {
	return func(c *config) { c.progress = fn }
}

// WithTimeout sets the HTTP client timeout for download requests.
func WithTimeout(d time.Duration) Option {
	return func(c *config) { c.timeout = d }
}

// WithHTTPClient overrides the HTTP client used for downloads.
func WithHTTPClient(client *http.Client) Option {
	return func(c *config) { c.httpClient = client }
}

// WithSkipIfExists controls whether Fetch returns an already-cached local file
// without touching the network (enabled by default).
func WithSkipIfExists(skip bool) Option {
	return func(c *config) { c.skipIfExists = skip }
}

// WithSHA256 sets an expected 64-character hex SHA-256 digest verified on both
// cached hits and completed downloads.
func WithSHA256(checksumHex string) Option {
	return func(c *config) { c.sha256Sum = strings.TrimSpace(checksumHex) }
}

// DefaultCacheDir returns the default root directory for cached .tflite models
// (LITERT_MODELS_DIR if set, otherwise <UserCacheDir>/litert-go/models).
func DefaultCacheDir() (string, error) {
	if env := strings.TrimSpace(os.Getenv("LITERT_MODELS_DIR")); env != "" {
		return env, nil
	}
	base, err := os.UserCacheDir()
	if err != nil {
		home, homeErr := os.UserHomeDir()
		if homeErr != nil {
			return "", errors.Join(err, homeErr)
		}
		return filepath.Join(home, ".litert-go", "models"), nil
	}
	return filepath.Join(base, "litert-go", "models"), nil
}
