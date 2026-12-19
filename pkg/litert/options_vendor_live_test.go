package litert_test

import (
	"context"
	"math"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func TestLiveVendorOptionsAndPerRunQoS(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	modelPath := testdataPath(t, "simple_l2_norm.tflite")

	opts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = opts.Close() }()

	if addErr := opts.AddAppleCoreAIOptions(litert.AppleCoreAIOptions{
		ComputeUnit:    new(litert.AppleCoreAIComputeUnitNeuralEngine),
		KeepModelCache: new(true),
	}); addErr != nil {
		t.Fatalf("AddAppleCoreAIOptions: %v", addErr)
	}
	if addErr := opts.AddIntelOpenVINOOptions(litert.IntelOpenVINOOptions{
		PerformanceMode: new(litert.IntelOpenVINOPerformanceModeLatency),
		GraphOverrides: map[int]litert.IntelOpenVINOGraphOverride{
			litert.IntelOpenVINOWildcardGraphIndex: {GraphBackend: new(litert.IntelOpenVINOGraphBackendCPU)},
		},
	}); addErr != nil {
		t.Fatalf("AddIntelOpenVINOOptions: %v", addErr)
	}
	if addErr := opts.AddQualcommOptions(litert.QualcommOptions{
		Backend:            new(litert.QualcommBackendHTP),
		HTPPerformanceMode: new(litert.QualcommHTPPerformanceBurst),
	}); addErr != nil {
		t.Fatalf("AddQualcommOptions: %v", addErr)
	}
	if addErr := opts.AddMediaTekOptions(litert.MediaTekOptions{
		PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed),
		BoostHint:       new(int32(50)),
	}); addErr != nil {
		t.Fatalf("AddMediaTekOptions: %v", addErr)
	}
	if addErr := opts.AddGoogleTensorOptions(litert.GoogleTensorOptions{
		PerformanceMode:       new(litert.GoogleTensorPerformanceBalanced),
		Enable4BitCompilation: new(true),
	}); addErr != nil {
		t.Fatalf("AddGoogleTensorOptions: %v", addErr)
	}

	eng, err := litert.Open(ctx, modelPath,
		litert.WithAppleCoreAIOptions(litert.AppleCoreAIOptions{ComputeUnit: new(litert.AppleCoreAIComputeUnitAuto)}),
		litert.WithIntelOpenVINOOptions(litert.IntelOpenVINOOptions{PerformanceMode: new(litert.IntelOpenVINOPerformanceModeLatency)}),
		litert.WithQualcommOptions(litert.QualcommOptions{LogLevel: new(litert.QualcommLogWarn)}),
		litert.WithMediaTekOptions(litert.MediaTekOptions{PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed)}),
		litert.WithGoogleTensorOptions(litert.GoogleTensorOptions{PerformanceMode: new(litert.GoogleTensorPerformanceBalanced)}),
	)
	if err != nil {
		t.Fatalf("Open with vendor options: %v", err)
	}
	defer func() { _ = eng.Close() }()

	pool, err := eng.NewRunnerPool(2,
		litert.WithPoolCompileOptions(
			litert.WithMediaTekOptions(litert.MediaTekOptions{BoostHint: new(int32(75))}),
			litert.WithQualcommOptions(litert.QualcommOptions{Profiling: new(litert.QualcommProfilingOff)}),
		),
	)
	if err != nil {
		t.Fatalf("NewRunnerPool with vendor options: %v", err)
	}
	defer func() { _ = pool.Close() }()

	runOpts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runOpts.Close() }()

	if addErr := runOpts.AddMediaTekOptions(litert.MediaTekOptions{
		BoostHint:       new(int32(50)),
		PerformanceMode: new(litert.MediaTekPerformanceSustainedSpeed),
	}); addErr != nil {
		t.Fatalf("runOpts.AddMediaTekOptions: %v", addErr)
	}

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 2.0
	}
	expected := float32(1.0 / math.Sqrt(768))

	inName := eng.DefaultSignature().InputNames()[0]
	out, err := eng.Run(ctx, litert.Inputs{inName: inData}, litert.WithRunOptions(runOpts))
	if err != nil {
		t.Fatalf("Engine.Run with vendor WithRunOptions: %v", err)
	}
	res, err := out.FirstSlice[float32]()
	if err != nil || math.Abs(float64(res[0]-expected)) > 1e-4 {
		t.Fatalf("Engine.Run got %v, err=%v", res[0], err)
	}
}
