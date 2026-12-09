package battery_test

import (
	"errors"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
)

// TestBatteryGPUOptionsValidationAndFallback validates GPUOptions serialization
// and boundary checks offline, then verifies AccelGPU|AccelCPU graceful fallback
// execution whenever a live LiteRT runtime is configured.
func TestBatteryGPUOptionsValidationAndFallback(t *testing.T) {
	backend := litert.GPUBackendAutomatic
	prec := litert.GPUPrecisionFP32
	prio := litert.GPUPriorityNormal
	wait := litert.GPUWaitPassive
	storage := litert.GPUStorageBuffer
	trueVal := true
	threads := 2

	validCfg := litert.GPUOptions{
		Backend:                &backend,
		Precision:              &prec,
		Priority:               &prio,
		WaitType:               &wait,
		BufferStorageType:      &storage,
		ConstantTensorsSharing: &trueVal,
		SerializeProgramCache:  &trueVal,
		SerializationDir:       t.TempDir(),
		ModelCacheKey:          "battery-gpu-smoke",
		NumThreadsToUpload:     &threads,
		NumThreadsToCompile:    &threads,
	}
	toml, err := validCfg.ToTOML()
	if err != nil {
		t.Fatalf("GPUOptions.ToTOML valid config failed: %v", err)
	}
	for _, key := range []string{"backend =", "precision =", "priority =", "wait_type =", "buffer_storage_type =", "model_cache_key ="} {
		if !strings.Contains(toml, key) {
			t.Fatalf("expected %q in GPUOptions TOML:\n%s", key, toml)
		}
	}

	// Negative / out-of-range option validation.
	badBackend := litert.GPUBackend(99)
	if vErr := (litert.GPUOptions{Backend: &badBackend}).Validate(); !errors.Is(vErr, litert.ErrInvalidArgument) {
		t.Fatalf("invalid GPUBackend: expected ErrInvalidArgument, got %v", vErr)
	}
	neg := -1
	if vErr := (litert.GPUOptions{KernelBatchSize: &neg}).Validate(); !errors.Is(vErr, litert.ErrInvalidArgument) {
		t.Fatalf("negative KernelBatchSize: expected ErrInvalidArgument, got %v", vErr)
	}

	// Live fallback check: AccelGPU|AccelCPU must run cleanly even on CPU-only hosts.
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	eng, err := litert.Open(ctx, testdataFixture(t, "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelGPU|litert.AccelCPU),
		litert.WithGPUOptions(validCfg),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open(AccelGPU|AccelCPU) failed: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	const nElems = 768
	in := make([]float32, nElems)
	for i := range in {
		in[i] = 2.0
	}
	inName := eng.DefaultSignature().Inputs()[0].Name
	outs, err := eng.Run(ctx, litert.Inputs{inName: in})
	if err != nil {
		t.Fatalf("Engine.Run(AccelGPU|AccelCPU): %v", err)
	}
	got, err := outs.FirstSlice[float32]()
	if err != nil || len(got) != nElems {
		t.Fatalf("FirstSlice: len=%d err=%v", len(got), err)
	}
	want := float32(1.0 / math.Sqrt(nElems))
	if math.Abs(float64(got[0]-want)) > 1e-3 {
		t.Fatalf("fallback L2 norm[0] = %v, want ~%v", got[0], want)
	}

	if dm, dmErr := eng.CompiledModel().DelegationMetrics(); dmErr == nil {
		t.Logf("AccelGPU|AccelCPU delegation: totalNodes=%d accelerators=%+v", dm.TotalNodeCount, dm.Accelerators)
	}
}

// TestBatteryGPUHardwareSmoke is an opt-in hardware accelerator smoke test
// enabled by setting LITERT_BATTERY_GPU=1 on GPU-capable hosts (for example
// self-hosted WebGPU, OpenCL, Vulkan, or Metal runners).
func TestBatteryGPUHardwareSmoke(t *testing.T) {
	if os.Getenv("LITERT_BATTERY_GPU") == "" {
		t.Skip("set LITERT_BATTERY_GPU=1 on a GPU-capable host to run strict hardware GPU battery tests")
	}

	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	backend := litert.GPUBackendAutomatic
	prec := litert.GPUPrecisionFP32
	cache := true

	eng, err := litert.Open(ctx, testdataFixture(t, "reverse_signature_model.tflite"),
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelGPU),
		litert.WithGPUOptions(litert.GPUOptions{
			Backend:               &backend,
			Precision:             &prec,
			SerializeProgramCache: &cache,
			SerializationDir:      t.TempDir(),
			ModelCacheKey:         "battery-gpu-strict",
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open(AccelGPU strict): %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	xVals := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	yVals := []float32{2, 3, 4, 5, 6, 7, 8, 9}

	// 1. Engine one-shot execution on GPU.
	outs, err := eng.Run(ctx, litert.Inputs{"x": xVals, "y": yVals}, litert.WithSignature("serving_default"))
	if err != nil {
		t.Fatalf("GPU Engine.Run: %v", err)
	}
	sums, err := outs.Slice[float32]("sum")
	if err != nil {
		t.Fatalf("GPU Slice(sum): %v", err)
	}
	prods, err := outs.Slice[float32]("prod")
	if err != nil {
		t.Fatalf("GPU Slice(prod): %v", err)
	}
	for i := range xVals {
		if math.Abs(float64(sums[i]-(xVals[i]+yVals[i]))) > 1e-3 ||
			math.Abs(float64(prods[i]-(xVals[i]*yVals[i]))) > 1e-3 {
			t.Fatalf("GPU Engine mismatch at %d: sum=%v prod=%v", i, sums[i], prods[i])
		}
	}

	// 2. Pipeline execution over GPU Runner.
	runner, err := eng.NewRunner(litert.WithSignature("serving_default"))
	if err != nil {
		t.Fatalf("GPU NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	type pair struct{ x, y []float32 }
	pipe, err := pipeline.New(runner,
		pipeline.Input(func(bufs *pipeline.InputBuffers, p pair) error {
			if wErr := bufs.BufferByName("x").WriteSlice(p.x); wErr != nil {
				return wErr
			}
			return bufs.BufferByName("y").WriteSlice(p.y)
		}),
		pipeline.Output(func(res *pipeline.Result) ([]float32, error) {
			return res.BufferByName("sum").ReadSlice[float32]()
		}),
	)
	if err != nil {
		t.Fatalf("GPU pipeline.New: %v", err)
	}
	gotSums, err := pipe.Run(ctx, pair{x: xVals, y: yVals})
	if err != nil || len(gotSums) != len(xVals) {
		t.Fatalf("GPU pipeline.Run: len=%d err=%v", len(gotSums), err)
	}
	for i := range xVals {
		if math.Abs(float64(gotSums[i]-(xVals[i]+yVals[i]))) > 1e-3 {
			t.Fatalf("GPU pipeline sum[%d] = %v, want %v", i, gotSums[i], xVals[i]+yVals[i])
		}
	}

	fullAccel, err := eng.CompiledModel().FullyAccelerated()
	if err != nil {
		t.Fatalf("FullyAccelerated: %v", err)
	}
	nonCPU, err := eng.CompiledModel().NonCPUFullyAccelerated()
	if err != nil {
		t.Fatalf("NonCPUFullyAccelerated: %v", err)
	}
	dm, err := eng.CompiledModel().DelegationMetrics()
	if err != nil {
		t.Fatalf("DelegationMetrics: %v", err)
	}
	t.Logf("Strict AccelGPU metrics: fullyAccelerated=%v nonCPU=%v totalNodes=%d accels=%+v",
		fullAccel, nonCPU, dm.TotalNodeCount, dm.Accelerators)
	if !fullAccel || !nonCPU {
		t.Fatalf("expected full non-CPU GPU delegation on reverse_signature_model, got fullyAccelerated=%v nonCPU=%v metrics=%+v",
			fullAccel, nonCPU, dm)
	}
}
