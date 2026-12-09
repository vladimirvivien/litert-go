package modelfetch

import (
	"bufio"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

type pathLock struct {
	ch   chan struct{}
	refs int
}

var (
	pathLocksMu sync.Mutex
	pathLocks   = make(map[string]*pathLock)
)

func lockPath(ctx context.Context, targetPath string) (func(), error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
	key, err := filepath.Abs(targetPath)
	if err != nil {
		key = filepath.Clean(targetPath)
	}
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}

	pathLocksMu.Lock()
	pl, ok := pathLocks[key]
	if !ok {
		pl = &pathLock{ch: make(chan struct{}, 1)}
		pathLocks[key] = pl
	}
	pl.refs++
	pathLocksMu.Unlock()

	releaseRef := func() {
		pathLocksMu.Lock()
		pl.refs--
		if pl.refs == 0 {
			delete(pathLocks, key)
		}
		pathLocksMu.Unlock()
	}

	var done <-chan struct{}
	if ctx != nil {
		done = ctx.Done()
	}
	select {
	case pl.ch <- struct{}{}:
	case <-done:
		releaseRef()
		return nil, ctx.Err()
	}

	return func() {
		<-pl.ch
		releaseRef()
	}, nil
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

func effectiveHTTPClient(base *http.Client, timeout time.Duration) *http.Client {
	client := cmp.Or(base, sharedHTTPClient())
	if timeout > 0 {
		clone := *client
		clone.Timeout = timeout
		return &clone
	}
	return client
}

func resolveAuthToken(explicit string, isHF bool) string {
	if explicit != "" {
		return explicit
	}
	if !isHF {
		return ""
	}
	return cmp.Or(os.Getenv("HF_TOKEN"), os.Getenv("HUGGING_FACE_HUB_TOKEN"))
}

func validateFilename(name string) error {
	if name == "" || name == "." || name == ".." ||
		strings.ContainsAny(name, `/\`) || filepath.Base(name) != name {
		return fmt.Errorf("modelfetch: invalid destination filename %q", name)
	}
	return nil
}

func validateSHA256Hex(s string) error {
	raw, err := hex.DecodeString(s)
	if err != nil || len(raw) != sha256.Size {
		return fmt.Errorf("modelfetch: invalid SHA-256 checksum %q", s)
	}
	return nil
}

// Fetch resolves and downloads a .tflite model from a Hugging Face reference
// ("owner/repo/.../model.tflite" or "hf:owner/repo/.../model.tflite") or a full
// HTTP(S) URL, caching the result locally and returning its file path.
//
// When the target model is already cached locally (and matches WithSHA256 when
// specified), Fetch returns immediately without network access. Otherwise it
// streams the file via HTTP Range resume into a temporary .download file and
// atomically renames it into place, failing fast on unreachable hosts or
// verification errors.
func Fetch(ctx context.Context, modelRef string, opts ...Option) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}

	c := config{
		skipIfExists: true,
		hfBaseURL:    defaultHFBaseURL,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&c)
		}
	}
	if c.sha256Sum != "" {
		if err := validateSHA256Hex(c.sha256Sum); err != nil {
			return "", err
		}
	}

	target, err := resolveModelIdentifier(modelRef, c.hfBaseURL)
	if err != nil {
		return "", err
	}

	destPath, err := resolveDestPath(&c, target)
	if err != nil {
		return "", err
	}
	if mkErr := os.MkdirAll(filepath.Dir(destPath), 0o755); mkErr != nil {
		return "", fmt.Errorf("modelfetch: create target dir: %w", mkErr)
	}

	unlock, err := lockPath(ctx, destPath)
	if err != nil {
		return "", err
	}
	defer unlock()

	if c.skipIfExists && matchesLocalCandidate(destPath, c.sha256Sum) {
		return destPath, nil
	}

	authToken := resolveAuthToken(c.authToken, target.IsHuggingFace)
	if dlErr := downloadAndVerify(ctx, target.URL, destPath, authToken, &c); dlErr != nil {
		return "", dlErr
	}
	return destPath, nil
}

func resolveDestPath(c *config, target ResolvedTarget) (string, error) {
	if c.filename != "" {
		if err := validateFilename(c.filename); err != nil {
			return "", err
		}
	}

	if c.dir != "" {
		name := cmp.Or(c.filename, target.Filename)
		if err := validateFilename(name); err != nil {
			return "", err
		}
		return filepath.Join(c.dir, name), nil
	}

	cacheRoot, err := DefaultCacheDir()
	if err != nil {
		return "", fmt.Errorf("modelfetch: resolve cache dir: %w", err)
	}
	if c.filename != "" {
		relDir := filepath.Dir(target.CacheRelPath)
		return filepath.Join(cacheRoot, relDir, c.filename), nil
	}
	return filepath.Join(cacheRoot, target.CacheRelPath), nil
}

func matchesLocalCandidate(path, sha256Sum string) bool {
	fi, err := os.Stat(path)
	if err != nil || fi.IsDir() || fi.Size() <= 0 {
		return false
	}
	if sha256Sum == "" {
		return true
	}
	match, err := verifyChecksum(path, sha256Sum)
	return err == nil && match
}

func newDownloadRequest(ctx context.Context, targetURL, authToken string, offset int64) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, http.NoBody)
	if err != nil {
		return nil, fmt.Errorf("modelfetch: create request: %w", err)
	}
	if authToken != "" {
		req.Header.Set("Authorization", "Bearer "+authToken)
	}
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
	return req, nil
}

func openTruncatedDownload(partPath string, contentLength int64) (*os.File, int64, error) {
	totalSize := int64(-1)
	if contentLength > 0 {
		totalSize = contentLength
	}
	file, err := os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return nil, 0, fmt.Errorf("modelfetch: open file: %w", err)
	}
	return file, totalSize, nil
}

func downloadAndVerify(ctx context.Context, targetURL, destPath, authToken string, c *config) error {
	partPath := destPath + ".download"

	var existingSize int64
	if fi, err := os.Stat(partPath); err == nil && !fi.IsDir() {
		existingSize = fi.Size()
	}

	req, err := newDownloadRequest(ctx, targetURL, authToken, existingSize)
	if err != nil {
		return err
	}

	client := effectiveHTTPClient(c.httpClient, c.timeout)
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("modelfetch: HTTP request failed: %w", err)
	}
	defer func() {
		if resp != nil && resp.Body != nil {
			_ = resp.Body.Close()
		}
	}()

	var file *os.File
	var totalSize int64 = -1

	switch resp.StatusCode {
	case http.StatusOK:
		existingSize = 0
		file, totalSize, err = openTruncatedDownload(partPath, resp.ContentLength)
		if err != nil {
			return err
		}
	case http.StatusPartialContent:
		if cr := resp.Header.Get("Content-Range"); cr != "" {
			start, _, ok := parseContentRange(cr)
			if !ok || start != uint64(existingSize) {
				return fmt.Errorf("modelfetch: unexpected Content-Range %q (want offset %d)", cr, existingSize)
			}
		}
		if resp.ContentLength > 0 {
			totalSize = existingSize + resp.ContentLength
		}
		file, err = os.OpenFile(partPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("modelfetch: open file for resume: %w", err)
		}
	case http.StatusRequestedRangeNotSatisfiable:
		_ = resp.Body.Close()
		resp = nil
		existingSize = 0
		retryReq, retryErr := newDownloadRequest(ctx, targetURL, authToken, 0)
		if retryErr != nil {
			return retryErr
		}
		resp, err = client.Do(retryReq)
		if err != nil {
			return fmt.Errorf("modelfetch: retry request: %w", err)
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("modelfetch: HTTP %s (%s)", resp.Status, targetURL)
		}
		file, totalSize, err = openTruncatedDownload(partPath, resp.ContentLength)
		if err != nil {
			return err
		}
	default:
		return fmt.Errorf("modelfetch: HTTP %s (%s)", resp.Status, targetURL)
	}
	defer func() {
		if file != nil {
			_ = file.Close()
		}
	}()

	bw := bufio.NewWriterSize(file, 256*1024)
	var sink io.Writer = bw
	var inlineHash hash.Hash
	if c.sha256Sum != "" && existingSize == 0 {
		inlineHash = sha256.New()
		sink = io.MultiWriter(bw, inlineHash)
	}

	var pw *progressWriter
	if c.progress != nil {
		pw = &progressWriter{
			writer:       sink,
			downloaded:   existingSize,
			total:        totalSize,
			onProgress:   c.progress,
			lastReportAt: time.Now(),
		}
		pw.report()
		sink = pw
	}

	if _, err = io.Copy(sink, resp.Body); err != nil {
		return fmt.Errorf("modelfetch: streaming download: %w", err)
	}
	if pw != nil {
		pw.report()
	}
	if err = bw.Flush(); err != nil {
		return fmt.Errorf("modelfetch: flush file: %w", err)
	}
	if err = file.Close(); err != nil {
		file = nil
		return fmt.Errorf("modelfetch: close file: %w", err)
	}
	file = nil

	if c.sha256Sum != "" {
		var match bool
		if inlineHash != nil {
			gotHex := hex.EncodeToString(inlineHash.Sum(nil))
			match = strings.EqualFold(gotHex, c.sha256Sum)
		} else {
			var sumErr error
			match, sumErr = verifyChecksum(partPath, c.sha256Sum)
			if sumErr != nil {
				return fmt.Errorf("modelfetch: verify checksum: %w", sumErr)
			}
		}
		if !match {
			_ = os.Remove(partPath)
			return fmt.Errorf("modelfetch: SHA-256 checksum mismatch for %s", destPath)
		}
	}

	if err = os.Rename(partPath, destPath); err != nil {
		return fmt.Errorf("modelfetch: finalize model file: %w", err)
	}
	return nil
}

type progressWriter struct {
	writer       io.Writer
	downloaded   int64
	total        int64
	onProgress   ProgressFunc
	lastReportAt time.Time
}

func (pw *progressWriter) Write(p []byte) (int, error) {
	n, err := pw.writer.Write(p)
	pw.downloaded += int64(n)
	if now := time.Now(); now.Sub(pw.lastReportAt) > 100*time.Millisecond {
		pw.report()
		pw.lastReportAt = now
	}
	return n, err
}

func (pw *progressWriter) report() {
	if pw.onProgress == nil {
		return
	}
	pct := -1.0
	if pw.total > 0 {
		pct = min((float64(pw.downloaded)/float64(pw.total))*100.0, 100.0)
	}
	pw.onProgress(pw.downloaded, pw.total, pct)
}

func parseContentRange(cr string) (start, end uint64, ok bool) {
	rest, hasBytes := strings.CutPrefix(strings.TrimSpace(cr), "bytes ")
	if !hasBytes {
		return 0, 0, false
	}
	rangePart, _, hasSlash := strings.Cut(rest, "/")
	if !hasSlash {
		return 0, 0, false
	}
	startStr, endStr, hasDash := strings.Cut(rangePart, "-")
	if !hasDash {
		return 0, 0, false
	}
	start, err := strconv.ParseUint(startStr, 10, 64)
	if err != nil {
		return 0, 0, false
	}
	end, err = strconv.ParseUint(endStr, 10, 64)
	if err != nil || end < start {
		return 0, 0, false
	}
	return start, end, true
}

func verifyChecksum(filePath, expectedHex string) (bool, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return false, err
	}
	defer func() { _ = f.Close() }()

	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		return false, err
	}
	return strings.EqualFold(hex.EncodeToString(h.Sum(nil)), expectedHex), nil
}
