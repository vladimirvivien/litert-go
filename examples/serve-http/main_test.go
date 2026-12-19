package main

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestResolvePoolSizing(t *testing.T) {
	tests := []struct {
		name        string
		pool        int
		threads     int
		gomaxprocs  int
		wantPool    int
		wantThreads int
		wantErr     bool
	}{
		{name: "auto_8_cores", pool: 0, threads: 0, gomaxprocs: 8, wantPool: 4, wantThreads: 2},
		{name: "auto_1_core", pool: 0, threads: 0, gomaxprocs: 1, wantPool: 1, wantThreads: 1},
		{name: "auto_0_defaults_to_1", pool: 0, threads: 0, gomaxprocs: 0, wantPool: 1, wantThreads: 1},
		{name: "explicit_values", pool: 3, threads: 2, gomaxprocs: 8, wantPool: 3, wantThreads: 2},
		{name: "auto_threads_from_pool", pool: 2, threads: 0, gomaxprocs: 8, wantPool: 2, wantThreads: 4},
		{name: "auto_pool_from_threads", pool: 0, threads: 3, gomaxprocs: 8, wantPool: 4, wantThreads: 3},
		{name: "negative_pool", pool: -1, threads: 1, gomaxprocs: 4, wantErr: true},
		{name: "negative_threads", pool: 1, threads: -2, gomaxprocs: 4, wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotPool, gotThreads, err := resolvePoolSizing(tc.pool, tc.threads, tc.gomaxprocs)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("resolvePoolSizing(%d, %d, %d) succeeded, want error", tc.pool, tc.threads, tc.gomaxprocs)
				}
				return
			}
			if err != nil {
				t.Fatalf("resolvePoolSizing(%d, %d, %d) unexpected error: %v", tc.pool, tc.threads, tc.gomaxprocs, err)
			}
			if gotPool != tc.wantPool || gotThreads != tc.wantThreads {
				t.Fatalf("resolvePoolSizing(%d, %d, %d) = (%d, %d), want (%d, %d)",
					tc.pool, tc.threads, tc.gomaxprocs, gotPool, gotThreads, tc.wantPool, tc.wantThreads)
			}
		})
	}
}

func TestInferHandlerValidation(t *testing.T) {
	srv := &inferenceServer{
		inputLen:   4,
		outputLen:  4,
		reqTimeout: time.Second,
	}
	h := srv.handler()

	oversized := `{"values":[` + strings.Repeat("1,", 600000) + `1]}`
	cases := []struct {
		name       string
		method     string
		body       string
		wantStatus int
	}{
		{name: "method_not_allowed", method: http.MethodGet, body: "", wantStatus: http.StatusMethodNotAllowed},
		{name: "malformed_json", method: http.MethodPost, body: `{"values":[1,`, wantStatus: http.StatusBadRequest},
		{name: "unknown_field", method: http.MethodPost, body: `{"values":[1,2,3,4],"extra":true}`, wantStatus: http.StatusBadRequest},
		{name: "wrong_length", method: http.MethodPost, body: `{"values":[1,2,3]}`, wantStatus: http.StatusBadRequest},
		{name: "trailing_json", method: http.MethodPost, body: `{"values":[1,2,3,4]}{}`, wantStatus: http.StatusBadRequest},
		{name: "oversized_body", method: http.MethodPost, body: oversized, wantStatus: http.StatusRequestEntityTooLarge},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequestWithContext(t.Context(), tc.method, "/infer", strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("%s %s status = %d, want %d (body=%s)", tc.method, tc.name, rec.Code, tc.wantStatus, rec.Body.String())
			}
		})
	}
}

func TestLiveServeHTTPConcurrentAndShutdown(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live serve-http test")
	}

	var beforeHandles int
	prof := litert.HandleProfile()
	if prof != nil {
		beforeHandles = prof.Count()
	}

	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
	srv, err := newInferenceServer(t.Context(), serverConfig{
		libDir:     libDir,
		modelPath:  modelPath,
		poolSize:   3,
		threads:    1,
		reqTimeout: 5 * time.Second,
	})
	if err != nil {
		t.Fatalf("newInferenceServer: %v", err)
	}

	ts := httptest.NewServer(srv.handler())
	client := ts.Client()

	// Verify /healthz metadata.
	healthReq, err := http.NewRequestWithContext(t.Context(), http.MethodGet, ts.URL+"/healthz", nil)
	if err != nil {
		t.Fatal(err)
	}
	healthResp, err := client.Do(healthReq)
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	var health healthResponse
	decErr := json.NewDecoder(healthResp.Body).Decode(&health)
	_ = healthResp.Body.Close()
	if decErr != nil {
		t.Fatalf("decode /healthz: %v", decErr)
	}
	if healthResp.StatusCode != http.StatusOK || health.Status != "ok" || health.PoolSize != 3 || health.InputLen != 768 {
		t.Fatalf("unexpected /healthz status=%d body=%+v", healthResp.StatusCode, health)
	}
	if health.ABI == "" || len(health.Accelerators) == 0 {
		t.Fatalf("expected non-empty ABI and accelerators in /healthz: %+v", health)
	}

	// Build shared valid JSON request payload.
	values := make([]float32, 768)
	for i := range values {
		values[i] = 2.0
	}
	bodyBytes, err := json.Marshal(inferRequest{Values: values})
	if err != nil {
		t.Fatal(err)
	}
	expected := float32(1.0 / math.Sqrt(768))

	// Run 16 concurrent POST /infer requests across 3 pool slots under -race.
	const workers = 16
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for range workers {
		wg.Go(func() {
			req, reqErr := http.NewRequestWithContext(t.Context(), http.MethodPost, ts.URL+"/infer", bytes.NewReader(bodyBytes))
			if reqErr != nil {
				errCh <- reqErr
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, doErr := client.Do(req)
			if doErr != nil {
				errCh <- doErr
				return
			}
			defer func() { _ = resp.Body.Close() }()
			if resp.StatusCode != http.StatusOK {
				errCh <- &statusError{code: resp.StatusCode}
				return
			}
			var out inferResponse
			if outErr := json.NewDecoder(resp.Body).Decode(&out); outErr != nil {
				errCh <- outErr
				return
			}
			if len(out.Values) != 768 || math.Abs(float64(out.Values[0]-expected)) > 1e-4 {
				errCh <- &payloadError{len: len(out.Values), first: out.Values[0], want: expected}
			}
		})
	}
	wg.Wait()
	close(errCh)
	for workerErr := range errCh {
		t.Error(workerErr)
	}

	// Verify a cancelled request context returns cleanly without leaking pool slots.
	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	canceledReq := httptest.NewRequestWithContext(canceledCtx, http.MethodPost, "/infer", bytes.NewReader(bodyBytes))
	canceledRec := httptest.NewRecorder()
	srv.handler().ServeHTTP(canceledRec, canceledReq)
	if canceledRec.Code == http.StatusOK {
		t.Fatalf("expected non-200 status for cancelled context, got 200")
	}
	if avail := srv.pool.Available(); avail != 3 {
		t.Fatalf("pool.Available() = %d after cancelled request, want 3", avail)
	}

	ts.Close()
	if closeErr := srv.close(); closeErr != nil {
		t.Fatalf("srv.close: %v", closeErr)
	}
	if prof != nil {
		if afterHandles := prof.Count(); afterHandles != beforeHandles {
			t.Fatalf("native handle leak detected: before=%d after=%d", beforeHandles, afterHandles)
		}
	}
}

type statusError struct{ code int }

func (e *statusError) Error() string {
	return http.StatusText(e.code)
}

type payloadError struct {
	len   int
	first float32
	want  float32
}

func (e *payloadError) Error() string {
	return "unexpected inference output payload"
}
