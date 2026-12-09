package battery_test

import (
	"context"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// TestBatteryTensorAndVisionZeroAllocHotPaths gates steady-state heap
// allocations across pure-Go tensor math, quantization, half-precision
// conversion, and pre-allocated vision preprocessing hot paths.
func TestBatteryTensorAndVisionZeroAllocHotPaths(t *testing.T) {
	const n = 256
	f32Src := make([]float32, n)
	f32Tmp := make([]float32, n)
	f32Dst := make([]float32, n)
	u8Buf := make([]uint8, n)
	i8Buf := make([]int8, n)
	f16Buf := make([]tensor.Float16, n)
	bf16Buf := make([]tensor.BFloat16, n)
	for i := range n {
		f32Src[i] = float32(i-128) * 0.01
	}
	qU8 := tensor.QuantParams{Scale: 1.0 / 255.0, ZeroPoint: 128}
	qI8 := tensor.QuantParams{Scale: 1.0 / 127.0, ZeroPoint: 0}

	assertZero := func(name string, fn func()) {
		t.Helper()
		fn() // warm once
		allocs := testing.AllocsPerRun(200, fn)
		if allocs != 0 {
			t.Errorf("%s allocated %.2f allocs/op, want 0", name, allocs)
		}
	}

	assertZero("tensor.Argmax", func() {
		_ = tensor.Argmax(f32Src)
	})
	assertZero("tensor.SoftmaxInPlace", func() {
		copy(f32Tmp, f32Src)
		tensor.SoftmaxInPlace(f32Tmp)
	})
	assertZero("tensor.L2NormalizeInPlace", func() {
		copy(f32Tmp, f32Src)
		tensor.L2NormalizeInPlace(f32Tmp)
	})
	assertZero("tensor.CosineSimilarity", func() {
		if _, err := tensor.CosineSimilarity(f32Src, f32Src); err != nil {
			t.Fatalf("CosineSimilarity: %v", err)
		}
	})
	assertZero("tensor.QuantizeUint8Into", func() {
		if err := tensor.QuantizeUint8Into(u8Buf, f32Src, qU8); err != nil {
			t.Fatalf("QuantizeUint8Into: %v", err)
		}
	})
	assertZero("tensor.DequantizeUint8Into", func() {
		if err := tensor.DequantizeUint8Into(f32Dst, u8Buf, qU8); err != nil {
			t.Fatalf("DequantizeUint8Into: %v", err)
		}
	})
	assertZero("tensor.QuantizeInt8Into", func() {
		if err := tensor.QuantizeInt8Into(i8Buf, f32Src, qI8); err != nil {
			t.Fatalf("QuantizeInt8Into: %v", err)
		}
	})
	assertZero("tensor.DequantizeInt8Into", func() {
		if err := tensor.DequantizeInt8Into(f32Dst, i8Buf, qI8); err != nil {
			t.Fatalf("DequantizeInt8Into: %v", err)
		}
	})
	assertZero("tensor.Float32ToFloat16Into", func() {
		if err := tensor.Float32ToFloat16Into(f16Buf, f32Src); err != nil {
			t.Fatalf("Float32ToFloat16Into: %v", err)
		}
	})
	assertZero("tensor.Float16ToFloat32Into", func() {
		if err := tensor.Float16ToFloat32Into(f32Dst, f16Buf); err != nil {
			t.Fatalf("Float16ToFloat32Into: %v", err)
		}
	})
	assertZero("tensor.Float32ToBFloat16Into", func() {
		if err := tensor.Float32ToBFloat16Into(bf16Buf, f32Src); err != nil {
			t.Fatalf("Float32ToBFloat16Into: %v", err)
		}
	})
	assertZero("tensor.BFloat16ToFloat32Into", func() {
		if err := tensor.BFloat16ToFloat32Into(f32Dst, bf16Buf); err != nil {
			t.Fatalf("BFloat16ToFloat32Into: %v", err)
		}
	})

	// Vision zero-alloc fast path (matching-size *image.RGBA + ResizeStretch + *Into).
	const imgW, imgH = 32, 32
	rgba := image.NewRGBA(image.Rect(0, 0, imgW, imgH))
	for y := range imgH {
		for x := range imgW {
			rgba.SetRGBA(x, y, color.RGBA{R: byte(x * 8), G: byte(y * 8), B: 120, A: 255})
		}
	}
	vCfg := vision.Config{
		Width:      imgW,
		Height:     imgH,
		ResizeMode: vision.ResizeStretch,
	}
	vF32 := make([]float32, imgW*imgH*3)
	vU8 := make([]uint8, imgW*imgH*3)
	vI8 := make([]int8, imgW*imgH*3)

	assertZero("vision.PreprocessFloat32Into", func() {
		if _, err := vision.PreprocessFloat32Into(vF32, rgba, vCfg); err != nil {
			t.Fatalf("PreprocessFloat32Into: %v", err)
		}
	})
	assertZero("vision.PreprocessUint8Into", func() {
		if _, err := vision.PreprocessUint8Into(vU8, rgba, vCfg); err != nil {
			t.Fatalf("PreprocessUint8Into: %v", err)
		}
	})
	assertZero("vision.PreprocessInt8Into", func() {
		if _, err := vision.PreprocessInt8Into(vI8, rgba, vCfg); err != nil {
			t.Fatalf("PreprocessInt8Into: %v", err)
		}
	})

	lb := vision.LetterboxInfo{SrcWidth: 640, SrcHeight: 360, DstWidth: 320, DstHeight: 320, Scale: 0.5, PadX: 0, PadY: 70}
	box := tensor.Box{YMin: 0.25, XMin: 0.1, YMax: 0.75, XMax: 0.9}
	assertZero("vision.UnletterboxBox", func() {
		_ = vision.UnletterboxBox(box, lb)
	})
}

// TestBatteryRuntimeAndPipelineAllocGate enforces steady-state heap allocation
// ceilings on litert.Runner, TensorBuffer I/O, and Runner-backed Pipeline.Run.
func TestBatteryRuntimeAndPipelineAllocGate(t *testing.T) {
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataFixture(t, "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	const nElems = 768
	inData := make([]float32, nElems)
	outData := make([]float32, nElems)
	for i := range inData {
		inData[i] = 1.0
	}

	// Warm all paths before measuring.
	if wErr := runner.Input(0).WriteSlice(inData); wErr != nil {
		t.Fatal(wErr)
	}
	if rErr := runner.Run(ctx); rErr != nil {
		t.Fatal(rErr)
	}
	if rErr := runner.RunWithOptions(ctx, nil); rErr != nil {
		t.Fatal(rErr)
	}
	if rdErr := runner.Output(0).ReadSliceInto(outData); rdErr != nil {
		t.Fatal(rdErr)
	}

	assertMaxAllocs := func(name string, maxAllocs float64, fn func() error) {
		t.Helper()
		var runErr error
		allocs := testing.AllocsPerRun(200, func() {
			runErr = fn()
		})
		if runErr != nil {
			t.Fatalf("%s failed: %v", name, runErr)
		}
		if allocs > maxAllocs {
			t.Errorf("%s allocated %.2f allocs/op, exceeds regression gate %.2f", name, allocs, maxAllocs)
		}
	}

	assertMaxAllocs("Runner.Run", 0, func() error {
		return runner.Run(ctx)
	})
	assertMaxAllocs("Runner.RunWithOptions(nil)", 0, func() error {
		return runner.RunWithOptions(ctx, nil)
	})
	assertMaxAllocs("TensorBuffer.WriteSlice", 0, func() error {
		return runner.Input(0).WriteSlice(inData)
	})
	assertMaxAllocs("TensorBuffer.ReadSliceInto", 0, func() error {
		return runner.Output(0).ReadSliceInto(outData)
	})
	assertMaxAllocs("TensorBuffer.ViewWrite", 0, func() error {
		return runner.Input(0).ViewWrite(func(dst []float32) error {
			dst[0] = 1.0
			return nil
		})
	})
	assertMaxAllocs("TensorBuffer.ViewRead", 0, func() error {
		return runner.Output(0).ViewRead(func(src []float32) error {
			_ = src[0]
			return nil
		})
	})

	// Runner-backed Pipeline.Run steady-state allocation regression gate.
	// Using a custom output decoder that copies into caller-owned outData
	// isolates pipeline dispatch overhead from output slice allocation.
	pipe, err := pipeline.New(runner,
		pipeline.Vector[float32](),
		pipeline.Output(func(res *pipeline.Result) (float32, error) {
			var first float32
			rdErr := res.Buffer(0).ViewRead(func(src []float32) error {
				copy(outData, src)
				first = src[0]
				return nil
			})
			return first, rdErr
		}),
	)
	if err != nil {
		t.Fatalf("pipeline.New: %v", err)
	}
	want := float32(1.0 / math.Sqrt(nElems))
	firstVal, err := pipe.Run(ctx, inData)
	if err != nil || math.Abs(float64(firstVal-want)) > 1e-4 {
		t.Fatalf("warmup pipe.Run = %v, %v (want ~%v)", firstVal, err, want)
	}

	// Gate steady-state Pipeline.Run overhead on a fixed Runner to a tight ceiling
	// (observed 5 allocs/op under -race on amd64; <= 8 catches any accidental buffer copy).
	assertMaxAllocs("Pipeline.Run(Runner, Vector->ViewRead)", 8, func() error {
		_, rErr := pipe.Run(ctx, inData)
		return rErr
	})
}
