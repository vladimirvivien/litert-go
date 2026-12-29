package e2e_test

import (
	"context"
	"fmt"
	"math"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func TestE2EModularRuntimeCapabilitiesAndOptions(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	plat, err := libfetch.Platform()
	if err != nil {
		t.Fatalf("libfetch.Platform: %v", err)
	}
	if plat == "" {
		t.Fatal("libfetch.Platform returned empty string")
	}
	for _, tc := range []struct {
		raw  string
		want libfetch.Vendor
	}{
		{"nvidia", libfetch.VendorNvidia},
		{"apple_coreai", libfetch.VendorAppleCoreAI},
		{"all", libfetch.VendorAll},
	} {
		got, parseErr := libfetch.ParseVendor(tc.raw)
		if parseErr != nil || got != tc.want {
			t.Fatalf("libfetch.ParseVendor(%q) = (%q, %v), want (%q, nil)", tc.raw, got, parseErr, tc.want)
		}
	}
	if _, parseErr := libfetch.ParseVendor("unknown"); parseErr == nil {
		t.Fatal("libfetch.ParseVendor(\"unknown\") succeeded, want error")
	}

	for _, tc := range []struct {
		bt   litert.BufferType
		want bool
	}{
		{litert.BufferType(100), true},
		{litert.BufferType(101), true},
		{litert.BufferType(102), true},
		{litert.BufferType(199), true},
		{litert.BufferHostMemory, false},
	} {
		if got := tc.bt.IsUserCustom(); got != tc.want {
			t.Fatalf("BufferType(%d).IsUserCustom() = %v, want %v", tc.bt, got, tc.want)
		}
	}

	ctx := context.Background()
	modelPath := testdataFixture(t, "simple_l2_norm.tflite")

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithDispatchLibraryDir(libDir),
		litert.WithCompilerPluginLibraryDir(t.TempDir()),
		litert.WithCacheDir(t.TempDir()),
		litert.WithCPUOptions(litert.CPUOptions{KernelMode: litert.KernelDelegate}),
		litert.WithCompilerOptions(litert.CompilerOptions{
			PartitionStrategy: new(litert.PartitionStrategyAcyclic),
			MaxPartitions:     new(4),
		}),
		litert.WithAppleCoreAIOptions(litert.AppleCoreAIOptions{
			ComputeUnit:    new(litert.AppleCoreAIComputeUnitAuto),
			KeepModelCache: new(true),
		}),
		litert.WithIntelOpenVINOOptions(litert.IntelOpenVINOOptions{
			PerformanceMode: new(litert.IntelOpenVINOPerformanceModeLatency),
			GraphOverrides: map[int]litert.IntelOpenVINOGraphOverride{
				litert.IntelOpenVINOWildcardGraphIndex: {GraphBackend: new(litert.IntelOpenVINOGraphBackendCPU)},
			},
		}),
		litert.WithQualcommOptions(litert.QualcommOptions{
			LogLevel:           new(litert.QualcommLogWarn),
			Backend:            new(litert.QualcommBackendHTP),
			HTPPerformanceMode: new(litert.QualcommHTPPerformanceBurst),
		}),
		litert.WithMediaTekOptions(litert.MediaTekOptions{
			PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed),
			BoostHint:       new(int32(50)),
		}),
		litert.WithGoogleTensorOptions(litert.GoogleTensorOptions{
			PerformanceMode:       new(litert.GoogleTensorPerformanceBalanced),
			Enable4BitCompilation: new(true),
		}),
	)
	if err != nil {
		t.Fatalf("litert.Open with modular options: %v", err)
	}
	defer func() { _ = eng.Close() }()

	engAccels, err := eng.Accelerators()
	if err != nil {
		t.Fatalf("eng.Accelerators: %v", err)
	}
	envAccels, err := eng.Environment().Accelerators()
	if err != nil {
		t.Fatalf("eng.Environment().Accelerators: %v", err)
	}
	if len(engAccels) == 0 || len(engAccels) != len(envAccels) {
		t.Fatalf("accelerator list mismatch: eng=%+v env=%+v", engAccels, envAccels)
	}
	var hasCPU bool
	for i, a := range engAccels {
		if a.HardwareSupport&litert.AccelCPU != 0 {
			hasCPU = true
		}
		if a.Index != envAccels[i].Index || a.HardwareSupport != envAccels[i].HardwareSupport || a.Name != envAccels[i].Name || a.Version != envAccels[i].Version {
			t.Fatalf("accelerator[%d] mismatch: eng=%+v env=%+v", i, a, envAccels[i])
		}
	}
	if !hasCPU {
		t.Fatalf("expected AccelCPU in reported accelerators: %+v", engAccels)
	}

	pool, err := eng.NewRunnerPool(2,
		litert.WithPoolCompileOptions(
			litert.WithCPUOptions(litert.CPUOptions{KernelMode: litert.KernelDelegate, NumThreads: 1}),
			litert.WithMediaTekOptions(litert.MediaTekOptions{BoostHint: new(int32(75))}),
		),
	)
	if err != nil {
		t.Fatalf("eng.NewRunnerPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	inName := eng.DefaultSignature().InputNames()[0]
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}
	expected := float32(1.0 / math.Sqrt(768))

	const workers = 4
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			out, runErr := pool.Run(ctx, litert.Inputs{inName: inData})
			if runErr != nil {
				errs <- fmt.Errorf("worker %d pool.Run: %w", id, runErr)
				return
			}
			res, sliceErr := out.FirstSlice[float32]()
			if sliceErr != nil {
				errs <- fmt.Errorf("worker %d FirstSlice: %w", id, sliceErr)
				return
			}
			if len(res) != 768 || math.Abs(float64(res[0]-expected)) > 1e-4 {
				errs <- fmt.Errorf("worker %d got len=%d first=%v, want ~%v", id, len(res), res[0], expected)
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}

	runOpts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatalf("litert.NewOptions: %v", err)
	}
	defer func() { _ = runOpts.Close() }()
	if addErr := runOpts.AddMediaTekOptions(litert.MediaTekOptions{
		BoostHint:       new(int32(50)),
		PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed),
	}); addErr != nil {
		t.Fatalf("runOpts.AddMediaTekOptions: %v", addErr)
	}
	if addErr := runOpts.AddGPUOptions(litert.GPUOptions{
		EnableMetalResidencySet: new(true),
	}); addErr != nil {
		t.Fatalf("runOpts.AddGPUOptions: %v", addErr)
	}

	runOut, err := eng.Run(ctx, litert.Inputs{inName: inData}, litert.WithRunOptions(runOpts))
	if err != nil {
		t.Fatalf("eng.Run with WithRunOptions: %v", err)
	}
	res, err := runOut.FirstSlice[float32]()
	if err != nil || len(res) != 768 || math.Abs(float64(res[0]-expected)) > 1e-4 {
		t.Fatalf("eng.Run WithRunOptions got first=%v err=%v, want ~%v", res[0], err, expected)
	}

	root := repoRoot(t)
	inspectModel := filepath.Join(root, "testdata", "simple_l2_norm.tflite")
	cmd := exec.CommandContext(ctx, "go", "run", "./examples/inspect", "-lib", libDir, "-model", inspectModel)
	cmd.Dir = root
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("examples/inspect failed: %v\n%s", err, string(output))
	}
	outStr := string(output)
	if !strings.Contains(outStr, "LiteRT ABI:") {
		t.Fatalf("examples/inspect output missing %q:\n%s", "LiteRT ABI:", outStr)
	}
	if !strings.Contains(outStr, "Accelerators:") {
		t.Fatalf("examples/inspect output missing %q:\n%s", "Accelerators:", outStr)
	}
}

type e2eAddKernel struct{}

func (e2eAddKernel) Init([]byte) error { return nil }
func (e2eAddKernel) OutputLayouts(inputs []litert.Layout) ([]litert.Layout, error) {
	return []litert.Layout{inputs[0].Clone()}, nil
}
func (e2eAddKernel) Run(inputs, outputs []*litert.TensorBuffer) error {
	a, err := inputs[0].ReadSlice[float32]()
	if err != nil {
		return err
	}
	b, err := inputs[1].ReadSlice[float32]()
	if err != nil {
		return err
	}
	return outputs[0].ViewWrite(func(dst []float32) error {
		for i := range a {
			dst[i] = a[i] + b[i]
		}
		return nil
	})
}
func (e2eAddKernel) Close() error { return nil }

func TestE2EObservabilityEventsCustomOpAndChaining(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := context.Background()
	l2Path := testdataFixture(t, "simple_l2_norm.tflite")

	// 1. Metrics, profiler events & dispatch annotations.
	eng, err := litert.Open(ctx, l2Path,
		litert.WithLibDir(libDir),
		litert.WithRuntimeOptions(litert.RuntimeOptions{EnableProfiling: new(true)}),
	)
	if err != nil {
		t.Fatalf("litert.Open: %v", err)
	}
	cm := eng.CompiledModel()
	if sErr := eng.SetDispatchAnnotation("stage", "e2e"); sErr != nil {
		t.Fatalf("SetDispatchAnnotation: %v", sErr)
	}
	if val, ok, gErr := eng.DispatchAnnotation("stage"); gErr != nil || !ok || val != "e2e" {
		t.Fatalf("DispatchAnnotation = (%q, %v, %v)", val, ok, gErr)
	}
	if rErr := eng.RemoveDispatchAnnotation("stage"); rErr != nil {
		t.Fatalf("RemoveDispatchAnnotation: %v", rErr)
	}
	prof, err := cm.Profiler()
	if err != nil {
		t.Fatalf("Profiler: %v", err)
	}
	_ = prof.Start()
	_ = cm.StartMetricsCollection(0)
	inName := eng.DefaultSignature().InputNames()[0]
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}
	if _, runErr := eng.Run(ctx, litert.Inputs{inName: inData}); runErr != nil {
		t.Fatalf("eng.Run: %v", runErr)
	}
	_, _ = cm.StopMetricsCollection()
	_ = prof.Stop()
	if _, evErr := prof.Events(); evErr != nil {
		t.Fatalf("prof.Events: %v", evErr)
	}
	if closeErr := eng.Close(); closeErr != nil {
		t.Fatalf("eng.Close: %v", closeErr)
	}

	// 2. Custom operator kernel execution.
	customPath := testdataFixture(t, "simple_model_custom_op.tflite")
	cEng, err := litert.Open(ctx, customPath,
		litert.WithLibDir(libDir),
		litert.WithCustomOpKernel("MyCustomOp", 1, e2eAddKernel{}),
	)
	if err != nil {
		t.Fatalf("litert.Open custom op: %v", err)
	}
	cSig := cEng.DefaultSignature()
	n, _ := cSig.Inputs()[0].Type.NumElements()
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range n {
		a[i] = float32(i)
		b[i] = 3.0
	}
	cOut, err := cEng.Run(ctx, litert.Inputs{cSig.InputNames()[0]: a, cSig.InputNames()[1]: b})
	if err != nil {
		_ = cEng.Close()
		t.Fatalf("custom op Run: %v", err)
	}
	got, err := cOut.FirstSlice[float32]()
	_ = cEng.Close()
	if err != nil || len(got) != n || math.Abs(float64(got[n-1]-(a[n-1]+3.0))) > 1e-5 {
		t.Fatalf("custom op output mismatch: len=%d err=%v", len(got), err)
	}

	// 3. Two-stage buffer chaining + CloneTo.
	env, err := litert.NewEnvironment()
	if err != nil {
		t.Fatalf("NewEnvironment: %v", err)
	}
	defer func() { _ = env.Close() }()
	model, err := litert.OpenModelFromFile(env, l2Path)
	if err != nil {
		t.Fatalf("OpenModelFromFile: %v", err)
	}
	defer func() { _ = model.Close() }()
	opts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatalf("NewOptions: %v", err)
	}
	defer func() { _ = opts.Close() }()
	stageA, err := litert.Compile(env, model, opts)
	if err != nil {
		t.Fatalf("Compile stageA: %v", err)
	}
	defer func() { _ = stageA.Close() }()
	stageB, err := litert.Compile(env, model, opts)
	if err != nil {
		t.Fatalf("Compile stageB: %v", err)
	}
	defer func() { _ = stageB.Close() }()

	inA, _ := stageA.CreateInputBuffers(0)
	mid, _ := stageA.CreateOutputBuffers(0)
	outB, _ := stageB.CreateOutputBuffers(0)
	defer func() {
		for _, buf := range inA {
			_ = buf.Close()
		}
		for _, buf := range mid {
			_ = buf.Close()
		}
		for _, buf := range outB {
			_ = buf.Close()
		}
	}()
	if wErr := inA[0].WriteSlice(inData); wErr != nil {
		t.Fatalf("inA.WriteSlice: %v", wErr)
	}
	if rErr := stageA.Run(ctx, 0, inA, mid); rErr != nil {
		t.Fatalf("stageA.Run: %v", rErr)
	}
	if rErr := stageB.Run(ctx, 0, mid, outB); rErr != nil {
		t.Fatalf("stageB.Run: %v", rErr)
	}
	cloned, err := outB[0].CloneTo(env, litert.BufferHostMemory)
	if err != nil {
		t.Fatalf("CloneTo: %v", err)
	}
	defer func() { _ = cloned.Close() }()
	res, err := cloned.ReadSlice[float32]()
	if err != nil || len(res) != 768 {
		t.Fatalf("cloned.ReadSlice: len=%d err=%v", len(res), err)
	}
	var sumSq float64
	for _, v := range res {
		sumSq += float64(v) * float64(v)
	}
	if math.Abs(sumSq-1.0) > 1e-3 {
		t.Fatalf("chained norm^2 = %v, want ~1.0", sumSq)
	}
}
