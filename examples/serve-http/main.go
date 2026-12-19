// Command serve-http runs a concurrent stdlib net/http inference server backed
// by litert.Engine and litert.RunnerPool with request timeouts, backpressure,
// startup warmup, and graceful shutdown.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"syscall"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

const (
	maxRequestBytes = 1 << 20 // 1 MiB JSON request payload cap.
	shutdownTimeout = 10 * time.Second
)

type serverConfig struct {
	libDir     string
	modelPath  string
	poolSize   int
	threads    int
	reqTimeout time.Duration
	useGPU     bool
	cacheDir   string
}

type inferenceServer struct {
	eng          *litert.Engine
	pool         *litert.RunnerPool
	abi          string
	accelerators []string
	inputName    string
	inputLen     int
	outputLen    int
	poolSize     int
	reqTimeout   time.Duration
}

type inferRequest struct {
	Values []float32 `json:"values"`
}

type inferResponse struct {
	Values    []float32 `json:"values"`
	LatencyMS float64   `json:"latency_ms"`
}

type healthResponse struct {
	Status        string   `json:"status"`
	ABI           string   `json:"abi"`
	Accelerators  []string `json:"accelerators"`
	PoolSize      int      `json:"pool_size"`
	PoolAvailable int      `json:"pool_available"`
	InputName     string   `json:"input_name"`
	InputLen      int      `json:"input_len"`
	OutputLen     int      `json:"output_len"`
	LiveHandles   int      `json:"live_handles"`
}

type errorResponse struct {
	Error string `json:"error"`
}

func resolvePoolSizing(poolSize, threads, gomaxprocs int) (int, int, error) {
	if poolSize < 0 {
		return 0, 0, fmt.Errorf("pool size cannot be negative: %d", poolSize)
	}
	if threads < 0 {
		return 0, 0, fmt.Errorf("threads cannot be negative: %d", threads)
	}
	if gomaxprocs < 1 {
		gomaxprocs = 1
	}
	if poolSize == 0 {
		poolSize = max(1, gomaxprocs/2)
	}
	if threads == 0 {
		threads = max(1, gomaxprocs/poolSize)
	}
	return poolSize, threads, nil
}

func newInferenceServer(ctx context.Context, cfg serverConfig) (*inferenceServer, error) {
	poolSize, threads, sizeErr := resolvePoolSizing(cfg.poolSize, cfg.threads, runtime.GOMAXPROCS(0))
	if sizeErr != nil {
		return nil, sizeErr
	}
	if cfg.reqTimeout <= 0 {
		return nil, fmt.Errorf("request timeout must be positive, got %s", cfg.reqTimeout)
	}

	accel := litert.AccelCPU
	if cfg.useGPU {
		accel = litert.AccelGPU | litert.AccelCPU
	}
	cpuOpts := litert.CPUOptions{
		KernelMode: litert.KernelDelegate,
		NumThreads: threads,
	}

	openOpts := []litert.OpenOption{
		litert.WithLibDir(cfg.libDir),
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(cpuOpts),
		litert.WithLogSeverity(litert.LogWarning),
	}
	compileOpts := []litert.CompileOption{
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(cpuOpts),
	}
	if cfg.cacheDir != "" {
		openOpts = append(openOpts, litert.WithCacheDir(cfg.cacheDir))
		if cfg.useGPU {
			gpuOpts := litert.GPUOptions{
				SerializationDir:      cfg.cacheDir,
				ModelCacheKey:         "serve-http",
				SerializeProgramCache: new(true),
			}
			openOpts = append(openOpts, litert.WithGPUOptions(gpuOpts))
			compileOpts = append(compileOpts, litert.WithGPUOptions(gpuOpts))
		}
	}

	eng, openErr := litert.Open(ctx, cfg.modelPath, openOpts...)
	if openErr != nil {
		return nil, fmt.Errorf("open model: %w", openErr)
	}

	cleanupEng := true
	defer func() {
		if cleanupEng {
			_ = eng.Close()
		}
	}()

	sig := eng.DefaultSignature()
	if sig == nil || len(sig.Inputs()) == 0 || len(sig.Outputs()) == 0 {
		return nil, errors.New("model signature missing inputs or outputs")
	}
	inSpec := sig.Inputs()[0]
	outSpec := sig.Outputs()[0]
	if inSpec.Type.ElementType != litert.ElementFloat32 || outSpec.Type.ElementType != litert.ElementFloat32 {
		return nil, fmt.Errorf("expected float32 input/output tensors, got %s -> %s", inSpec.Type.ElementType, outSpec.Type.ElementType)
	}
	inLen, inOK := inSpec.Type.NumElements()
	outLen, outOK := outSpec.Type.NumElements()
	if !inOK || !outOK || inLen == 0 || outLen == 0 {
		return nil, fmt.Errorf("expected statically sized tensors, got input=%v output=%v", inSpec.Type.Shape, outSpec.Type.Shape)
	}

	pool, poolErr := eng.NewRunnerPool(poolSize, litert.WithPoolCompileOptions(compileOpts...))
	if poolErr != nil {
		return nil, fmt.Errorf("create runner pool: %w", poolErr)
	}

	cleanupPool := true
	defer func() {
		if cleanupPool {
			_ = pool.Close()
		}
	}()

	if warmErr := warmPool(ctx, pool, poolSize, inLen); warmErr != nil {
		return nil, warmErr
	}

	abi := ""
	if abiVer, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		abi = abiVer
	}
	var accelNames []string
	if accelInfos, accErr := eng.Accelerators(); accErr == nil {
		accelNames = make([]string, len(accelInfos))
		for i, info := range accelInfos {
			accelNames[i] = info.String()
		}
	}

	cleanupPool = false
	cleanupEng = false
	return &inferenceServer{
		eng:          eng,
		pool:         pool,
		abi:          abi,
		accelerators: accelNames,
		inputName:    inSpec.Name,
		inputLen:     inLen,
		outputLen:    outLen,
		poolSize:     poolSize,
		reqTimeout:   cfg.reqTimeout,
	}, nil
}

func warmPool(ctx context.Context, pool *litert.RunnerPool, poolSize, inputLen int) error {
	runners := make([]*litert.Runner, 0, poolSize)
	defer func() {
		for _, r := range runners {
			pool.Release(r)
		}
	}()

	zeroIn := make([]float32, inputLen)
	for range poolSize {
		r, acqErr := pool.Acquire(ctx)
		if acqErr != nil {
			return fmt.Errorf("warmup acquire: %w", acqErr)
		}
		runners = append(runners, r)
		if wErr := r.Input(0).WriteSlice(zeroIn); wErr != nil {
			return fmt.Errorf("warmup write: %w", wErr)
		}
		if rErr := r.Run(ctx); rErr != nil {
			return fmt.Errorf("warmup run: %w", rErr)
		}
	}
	return nil
}

func (s *inferenceServer) close() error {
	var errs []error
	if s.pool != nil {
		errs = append(errs, s.pool.Close())
	}
	if s.eng != nil {
		errs = append(errs, s.eng.Close())
	}
	return errors.Join(errs...)
}

func (s *inferenceServer) handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealth)
	mux.HandleFunc("POST /infer", s.handleInfer)
	return mux
}

func (s *inferenceServer) handleHealth(w http.ResponseWriter, _ *http.Request) {
	liveHandles := -1
	if prof := litert.HandleProfile(); prof != nil {
		liveHandles = prof.Count()
	}
	avail := 0
	if s.pool != nil {
		avail = s.pool.Available()
	}
	writeJSON(w, http.StatusOK, healthResponse{
		Status:        "ok",
		ABI:           s.abi,
		Accelerators:  s.accelerators,
		PoolSize:      s.poolSize,
		PoolAvailable: avail,
		InputName:     s.inputName,
		InputLen:      s.inputLen,
		OutputLen:     s.outputLen,
		LiveHandles:   liveHandles,
	})
}

func (s *inferenceServer) handleInfer(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBytes)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()

	var req inferRequest
	if decErr := dec.Decode(&req); decErr != nil {
		if _, ok := errors.AsType[*http.MaxBytesError](decErr); ok {
			writeJSON(w, http.StatusRequestEntityTooLarge, errorResponse{Error: "request body exceeds 1 MiB limit"})
			return
		}
		writeJSON(w, http.StatusBadRequest, errorResponse{Error: fmt.Sprintf("invalid JSON request: %v", decErr)})
		return
	}
	var trailing any
	if trailErr := dec.Decode(&trailing); !errors.Is(trailErr, io.EOF) {
		writeJSON(w, http.StatusBadRequest, errorResponse{Error: "request body must contain a single JSON object"})
		return
	}
	if len(req.Values) != s.inputLen {
		writeJSON(w, http.StatusBadRequest, errorResponse{
			Error: fmt.Sprintf("expected %d float32 values, got %d", s.inputLen, len(req.Values)),
		})
		return
	}

	reqCtx, cancel := context.WithTimeout(r.Context(), s.reqTimeout)
	defer cancel()

	start := time.Now()
	out := make([]float32, s.outputLen)
	runErr := s.pool.Do(reqCtx, func(runner *litert.Runner) error {
		if wErr := runner.Input(0).WriteSlice(req.Values); wErr != nil {
			return wErr
		}
		if rErr := runner.Run(reqCtx); rErr != nil {
			return rErr
		}
		return runner.Output(0).ReadSliceInto(out)
	})
	if runErr != nil {
		switch {
		case errors.Is(runErr, context.DeadlineExceeded):
			writeJSON(w, http.StatusGatewayTimeout, errorResponse{Error: "inference timed out"})
		case errors.Is(runErr, context.Canceled), errors.Is(runErr, litert.ErrCancelled):
			writeJSON(w, http.StatusRequestTimeout, errorResponse{Error: "inference cancelled"})
		case errors.Is(runErr, litert.ErrClosed):
			writeJSON(w, http.StatusServiceUnavailable, errorResponse{Error: "inference server shutting down"})
		default:
			writeJSON(w, http.StatusInternalServerError, errorResponse{Error: fmt.Sprintf("inference failed: %v", runErr)})
		}
		return
	}

	writeJSON(w, http.StatusOK, inferResponse{
		Values:    out,
		LatencyMS: float64(time.Since(start).Microseconds()) / 1000.0,
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		log.Printf("serve-http: encode JSON response: %v", err)
	}
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "serve-http: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	addr := flag.String("addr", ":8080", "HTTP listen address")
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to statically sized float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	poolFlag := flag.Int("pool", 0, "number of concurrent RunnerPool slots (0 = max(1, GOMAXPROCS/2))")
	threadsFlag := flag.Int("threads", 0, "XNNPACK threads per pool slot (0 = max(1, GOMAXPROCS/pool))")
	timeout := flag.Duration("timeout", 5*time.Second, "per-request timeout covering pool wait and inference")
	useGPU := flag.Bool("gpu", false, "prefer GPU acceleration with CPU fallback")
	cacheDir := flag.String("cache-dir", "", "optional persistent compilation/program cache directory")
	flag.Parse()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	dir := *libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		fetchedDir, fetchErr := libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return fetchErr
		}
		dir = fetchedDir
	}

	infSrv, srvErr := newInferenceServer(ctx, serverConfig{
		libDir:     dir,
		modelPath:  *modelPath,
		poolSize:   *poolFlag,
		threads:    *threadsFlag,
		reqTimeout: *timeout,
		useGPU:     *useGPU,
		cacheDir:   *cacheDir,
	})
	if srvErr != nil {
		return srvErr
	}

	log.Printf("serve-http: listening on %s (abi=%s pool=%d input=%q[%d] output=[%d] accel=%v)",
		*addr, infSrv.abi, infSrv.poolSize, infSrv.inputName, infSrv.inputLen, infSrv.outputLen, infSrv.accelerators)

	httpSrv := &http.Server{
		Addr:              *addr,
		Handler:           infSrv.handler(),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		listenErr := httpSrv.ListenAndServe()
		if listenErr != nil && !errors.Is(listenErr, http.ErrServerClosed) {
			errCh <- listenErr
		}
		close(errCh)
	}()

	var runErr error
	select {
	case <-ctx.Done():
		log.Print("serve-http: shutting down")
	case listenErr := <-errCh:
		runErr = listenErr
	}

	shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	if shutdownErr := httpSrv.Shutdown(shutdownCtx); shutdownErr != nil {
		runErr = errors.Join(runErr, fmt.Errorf("http shutdown: %w", shutdownErr))
	}
	if closeErr := infSrv.close(); closeErr != nil {
		runErr = errors.Join(runErr, fmt.Errorf("close runtime: %w", closeErr))
	}
	if prof := litert.HandleProfile(); prof != nil {
		log.Printf("serve-http: live native handles after shutdown: %d", prof.Count())
	}
	return runErr
}
