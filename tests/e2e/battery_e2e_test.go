package e2e_test

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func TestE2EConcurrentStressAndLifecycleChurn(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	fixture := testdataFixture(t, "simple_l2_norm.tflite")

	inVec := make([]float32, 768)
	for i := range inVec {
		inVec[i] = 1.5
	}
	want := float32(1.0 / math.Sqrt(768))

	// Rapid Engine -> RunnerPool -> Pipeline -> concurrent runs -> Close churn.
	for iter := range 4 {
		eng, err := litert.Open(ctx, fixture,
			litert.WithLibDir(libDir),
			litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
			litert.WithLogSeverity(litert.LogWarning),
		)
		if err != nil {
			t.Fatalf("churn iter %d Open: %v", iter, err)
		}

		pool, err := eng.NewRunnerPool(3,
			litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
		)
		if err != nil {
			_ = eng.Close()
			t.Fatalf("churn iter %d NewRunnerPool: %v", iter, err)
		}

		p, err := pipeline.New(pool, pipeline.Vector[float32](), pipeline.Embedding(pipeline.L2Normalize()))
		if err != nil {
			_ = eng.Close()
			t.Fatalf("churn iter %d pipeline.New: %v", iter, err)
		}

		var wg sync.WaitGroup
		for range 6 {
			wg.Go(func() {
				for range 4 {
					out, rErr := p.Run(ctx, inVec)
					if rErr != nil || len(out) != 768 || math.Abs(float64(out[0]-want)) > 1e-4 {
						t.Errorf("churn iter %d Run mismatch: len=%d err=%v", iter, len(out), rErr)
						return
					}
				}
			})
		}
		wg.Wait()

		// Close Engine directly while pool is still open; Engine.Close must drain and close pool cleanly.
		if cErr := eng.Close(); cErr != nil {
			t.Fatalf("churn iter %d eng.Close: %v", iter, cErr)
		}
	}

	// Race Engine.Close against concurrent NewRunnerPool creation; must never crash or leak handles.
	for range 3 {
		eng, err := litert.Open(ctx, fixture,
			litert.WithLibDir(libDir),
			litert.WithLogSeverity(litert.LogWarning),
		)
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		wg.Go(func() {
			p, pErr := eng.NewRunnerPool(2)
			if pErr == nil {
				_ = p.Close()
			}
		})
		wg.Go(func() {
			_ = eng.Close()
		})
		wg.Wait()
	}
}

func TestE2EOpenFDPlatformBehavior(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	f, err := os.Open(testdataFixture(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	info, err := f.Stat()
	if err != nil {
		_ = f.Close()
		t.Fatal(err)
	}

	eng, openErr := litert.OpenFD(ctx, int(f.Fd()), 0, uint64(info.Size()),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	_ = f.Close() // Safe to close caller fd immediately after OpenFD returns.

	if runtime.GOOS == "windows" {
		if !errors.Is(openErr, litert.ErrUnsupported) {
			if eng != nil {
				_ = eng.Close()
			}
			t.Fatalf("Windows OpenFD: expected ErrUnsupported, got eng=%v err=%v", eng, openErr)
		}
		return
	}

	if openErr != nil {
		t.Fatalf("Unix OpenFD: %v", openErr)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	sig := eng.DefaultSignature()
	inVec := make([]float32, 768)
	for i := range inVec {
		inVec[i] = 2.0
	}
	outs, err := eng.Run(ctx, litert.Inputs{sig.Inputs()[0].Name: inVec})
	if err != nil {
		t.Fatalf("OpenFD Engine.Run: %v", err)
	}
	got, err := outs.FirstSlice[float32]()
	want := float32(1.0 / math.Sqrt(768))
	if err != nil || len(got) != 768 || math.Abs(float64(got[0]-want)) > 1e-4 {
		t.Fatalf("OpenFD output[0]=%v len=%d err=%v", got[0], len(got), err)
	}
}

func TestE2ETensorHalfPrecisionAndPostprocBattery(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	// 1. Float16 / BFloat16 batch conversions.
	vals := []float32{-3.5, -0.25, 0, 1.0, 42.5}
	f16 := make([]tensor.Float16, len(vals))
	if err := tensor.Float32ToFloat16Into(f16, vals); err != nil {
		t.Fatal(err)
	}
	backF16 := make([]float32, len(vals))
	if err := tensor.Float16ToFloat32Into(backF16, f16); err != nil {
		t.Fatal(err)
	}
	for i, want := range vals {
		if backF16[i] != want {
			t.Fatalf("Float16 round-trip[%d] = %v, want %v", i, backF16[i], want)
		}
	}

	bf16 := make([]tensor.BFloat16, len(vals))
	if err := tensor.Float32ToBFloat16Into(bf16, vals); err != nil {
		t.Fatal(err)
	}
	backBF16 := make([]float32, len(vals))
	if err := tensor.BFloat16ToFloat32Into(backBF16, bf16); err != nil {
		t.Fatal(err)
	}
	for i, want := range vals {
		if math.Abs(float64(backBF16[i]-want)) > 0.5 {
			t.Fatalf("BFloat16 round-trip[%d] = %v, want ~%v", i, backBF16[i], want)
		}
	}

	// 2. Shaped Tensor constructors, Reshape(-1), Slice, SliceRange, and segmentation ArgmaxMask.
	t2d, err := tensor.From2D([][]float32{{1, 2, 3}, {4, 5, 6}})
	if err != nil {
		t.Fatal(err)
	}
	reshaped, err := t2d.Reshape(3, -1)
	if err != nil || !reshaped.Shape.Equal(tensor.Shape{3, 2}) {
		t.Fatalf("Reshape(3, -1) = %v, %v", reshaped.Shape, err)
	}
	row1, err := reshaped.Slice(1)
	if err != nil || len(row1.Data) != 2 || row1.Data[0] != 3 || row1.Data[1] != 4 {
		t.Fatalf("Slice(1) = %+v, %v", row1, err)
	}
	rng, err := reshaped.SliceRange(1, 3)
	if err != nil || !rng.Shape.Equal(tensor.Shape{2, 2}) {
		t.Fatalf("SliceRange(1,3) = %+v, %v", rng, err)
	}

	mask, err := vision.ArgmaxMask([]float32{
		0.1, 0.9, 0.0,
		0.8, 0.1, 0.1,
		0.0, 0.2, 0.7,
		0.3, 0.4, 0.2,
	}, 2, 2, 3)
	if err != nil || len(mask) != 4 || mask[0] != 1 || mask[1] != 0 || mask[2] != 2 || mask[3] != 1 {
		t.Fatalf("ArgmaxMask = %v, %v", mask, err)
	}

	// 3. Live quantized mul_quant.tflite execution.
	ctx := t.Context()
	eng, err := litert.Open(ctx, testdataFixture(t, "mul_quant.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open mul_quant.tflite: %v", err)
	}
	defer func() { _ = eng.Close() }()

	sig := eng.DefaultSignature()
	inputs := make(litert.Inputs, len(sig.Inputs()))
	for _, sp := range sig.Inputs() {
		elems, ok := sp.Type.NumElements()
		if !ok || elems <= 0 {
			t.Fatalf("unexpected mul_quant input %v", sp)
		}
		inputs[sp.Name] = makeZeroTypedSlice(t, sp.Type.ElementType, elems, sp.Quantization)
	}
	outs, err := eng.Run(ctx, inputs)
	if err != nil || len(outs.Names()) != len(sig.Outputs()) {
		t.Fatalf("mul_quant Engine.Run: names=%v err=%v", outs.Names(), err)
	}
}

func TestE2EExampleCLIs(t *testing.T) {
	libDir := requireE2ERuntime(t)
	root := repoRoot(t)
	binDir := t.TempDir()
	exeSuffix := ""
	if runtime.GOOS == "windows" {
		exeSuffix = ".exe"
	}

	buildAndRun := func(t *testing.T, pkgRel string, args []string, wantSubstr string) {
		t.Helper()
		binName := filepath.Base(pkgRel) + exeSuffix
		binPath := filepath.Join(binDir, binName)

		buildCmd := exec.CommandContext(t.Context(), "go", "build", "-o", binPath, "./"+pkgRel)
		buildCmd.Dir = root
		if buildOut, err := buildCmd.CombinedOutput(); err != nil {
			t.Fatalf("go build ./%s failed: %v\n%s", pkgRel, err, buildOut)
		}

		runCmd := exec.CommandContext(t.Context(), binPath, args...)
		runCmd.Dir = root
		runCmd.Env = append(os.Environ(), "LITERT_LIB="+libDir)
		outBytes, err := runCmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s %v failed: %v\n%s", pkgRel, args, err, outBytes)
		}
		if wantSubstr != "" && !strings.Contains(string(outBytes), wantSubstr) {
			t.Fatalf("%s output missing %q:\n%s", pkgRel, wantSubstr, outBytes)
		}
	}

	// Offline/fixture CLI examples (always run when runtime is active).
	t.Run("quickstart", func(t *testing.T) {
		buildAndRun(t, "examples/quickstart", []string{"-lib", libDir}, "Output ")
	})
	t.Run("low-level", func(t *testing.T) {
		buildAndRun(t, "examples/low-level", []string{"-lib", libDir}, "Resolved shapes: in=[2, 3] out=[2, 3]")
	})
	t.Run("zerocopy", func(t *testing.T) {
		buildAndRun(t, "examples/zerocopy", []string{"-lib", libDir}, "Zero-copy output")
	})
	t.Run("embed-search", func(t *testing.T) {
		buildAndRun(t, "examples/embed-search", []string{"-lib", libDir}, "CosineSimilarity(baseline")
	})
	t.Run("inspect", func(t *testing.T) {
		buildAndRun(t, "examples/inspect", []string{"-lib", libDir, "-model", "testdata/simple_add_dynamic_shape.tflite"}, "Signature [0]")
	})
	t.Run("custom-op", func(t *testing.T) {
		buildAndRun(t, "examples/custom-op", []string{"-lib", libDir}, "RunnerPool (4 concurrent runs): verified")
	})
	t.Run("model-chain", func(t *testing.T) {
		buildAndRun(t, "examples/model-chain", []string{"-lib", libDir}, "Chained output (stageA + bias): [111 122 133 144]")
	})
	t.Run("observability", func(t *testing.T) {
		buildAndRun(t, "examples/observability", []string{"-lib", libDir}, "Standalone profiler: ok")
	})

	if testing.Short() {
		return
	}

	// Real-model CLI examples using downloaded models + ephemeral synthetic PNG/WAV inputs in t.TempDir().
	assetsDir := t.TempDir()
	pngPath := filepath.Join(assetsDir, "sample.png")
	if err := os.WriteFile(pngPath, encodePatternPNG(t, 320, 240, "checker"), 0o600); err != nil {
		t.Fatal(err)
	}

	var pcmBuf bytes.Buffer
	const rate = 16000
	for i := range rate {
		s := int16(12000 * math.Sin(2.0*math.Pi*440.0*float64(i)/float64(rate)))
		_ = binary.Write(&pcmBuf, binary.LittleEndian, s)
		_ = binary.Write(&pcmBuf, binary.LittleEndian, s)
	}
	wavPath := filepath.Join(assetsDir, "sample.wav")
	if err := os.WriteFile(wavPath, buildStereoWAV16(rate, pcmBuf.Bytes()), 0o600); err != nil {
		t.Fatal(err)
	}

	clsModel := downloadModel(t, modelImageClassifier)
	detModel := downloadModel(t, modelObjectDetector)
	audModel := downloadModel(t, modelAudioYAMNet)

	t.Run("classify-image", func(t *testing.T) {
		buildAndRun(t, "examples/classify-image", []string{
			"-lib", libDir, "-model", clsModel, "-image", pngPath, "-topk", "3",
		}, "[")
	})
	t.Run("detect-objects", func(t *testing.T) {
		buildAndRun(t, "examples/detect-objects", []string{
			"-lib", libDir, "-model", detModel, "-image", pngPath, "-threshold", "0.05",
		}, "")
	})
	t.Run("classify-audio", func(t *testing.T) {
		buildAndRun(t, "examples/classify-audio", []string{
			"-lib", libDir, "-model", audModel, "-wav", wavPath, "-topk", "3",
		}, "[")
	})
}
