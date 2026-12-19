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
