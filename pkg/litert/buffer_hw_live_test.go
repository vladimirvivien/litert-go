package litert

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestLiveHostBufferMetadataAndTwoStageChaining(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live external buffer & chaining tests")
	}
	if err := Init(libDir); err != nil {
		t.Fatalf("Init(%q): %v", libDir, err)
	}
	if prof := HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	env, err := NewEnvironment()
	if err != nil {
		t.Fatalf("NewEnvironment: %v", err)
	}
	defer func() { _ = env.Close() }()

	// 1. HostMemoryAddr & Offset on host-backed TensorBuffer + CloneTo/CopyBuffer.
	tt := TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{1, 768}}
	hostData := AllocAlignedBytes(768 * 4)
	hb, err := NewHostBuffer(tt, hostData)
	if err != nil {
		t.Fatalf("NewHostBuffer: %v", err)
	}
	defer func() { _ = hb.Close() }()

	addr, err := hb.HostMemoryAddr()
	if err != nil || addr == 0 {
		t.Fatalf("HostMemoryAddr() = (%#x, %v), want non-zero", addr, err)
	}
	off, err := hb.Offset()
	if err != nil || off != 0 {
		t.Fatalf("Offset() = (%d, %v), want (0, nil)", off, err)
	}
	// Wrong-type getters must return clean errors (never crash).
	if _, wErr := hb.OpenCLMemory(); wErr == nil {
		t.Fatal("expected error calling OpenCLMemory on host buffer")
	}
	if _, wErr := hb.VulkanMemory(); wErr == nil {
		t.Fatal("expected error calling VulkanMemory on host buffer")
	}
	if _, wErr := hb.GLBuffer(); wErr == nil {
		t.Fatal("expected error calling GLBuffer on host buffer")
	}

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = float32(i+1) * 0.125
	}
	if wErr := hb.WriteSlice(inData); wErr != nil {
		t.Fatalf("hb.WriteSlice: %v", wErr)
	}
	cloned, err := hb.CloneTo(env, BufferHostMemory)
	if err != nil {
		t.Fatalf("hb.CloneTo: %v", err)
	}
	defer func() { _ = cloned.Close() }()

	clonedVals, err := cloned.ReadSlice[float32]()
	if err != nil || len(clonedVals) != 768 || clonedVals[10] != inData[10] {
		t.Fatalf("CloneTo data mismatch: len=%d err=%v", len(clonedVals), err)
	}

	// 2. Two-stage device-resident model chaining (CPU) sharing one Environment.
	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
	model, err := OpenModelFromFile(env, modelPath)
	if err != nil {
		t.Fatalf("OpenModelFromFile: %v", err)
	}
	defer func() { _ = model.Close() }()

	runChain := func(label string, accel Accelerator) {
		t.Helper()
		opts, oErr := NewOptions(accel)
		if oErr != nil {
			t.Fatalf("%s NewOptions: %v", label, oErr)
		}
		stageA, cErrA := Compile(env, model, opts)
		if cErrA != nil {
			_ = opts.Close()
			if accel&AccelGPU != 0 {
				t.Logf("%s unavailable on this host: %v", label, cErrA)
				return
			}
			t.Fatalf("%s Compile stageA: %v", label, cErrA)
		}
		stageB, cErrB := Compile(env, model, opts)
		_ = opts.Close()
		if cErrB != nil {
			_ = stageA.Close()
			t.Fatalf("%s Compile stageB: %v", label, cErrB)
		}
		defer func() {
			_ = stageB.Close()
			_ = stageA.Close()
		}()

		inA, errA := stageA.CreateInputBuffers(0)
		if errA != nil {
			t.Fatalf("%s stageA.CreateInputBuffers: %v", label, errA)
		}
		defer func() {
			for _, b := range inA {
				_ = b.Close()
			}
		}()
		// Mid buffer serves as BOTH stageA output and stageB input with zero host readback.
		midBufs, errM := stageA.CreateOutputBuffers(0)
		if errM != nil {
			t.Fatalf("%s stageA.CreateOutputBuffers: %v", label, errM)
		}
		defer func() {
			for _, b := range midBufs {
				_ = b.Close()
			}
		}()
		outB, errB := stageB.CreateOutputBuffers(0)
		if errB != nil {
			t.Fatalf("%s stageB.CreateOutputBuffers: %v", label, errB)
		}
		defer func() {
			for _, b := range outB {
				_ = b.Close()
			}
		}()

		if wErr := inA[0].WriteSlice(inData); wErr != nil {
			t.Fatalf("%s inA[0].WriteSlice: %v", label, wErr)
		}
		bt, _ := midBufs[0].Type()
		t.Logf("%s mid buffer type=%s", label, bt)
		if bt == BufferWebGPUBuffer || bt == BufferWebGPUBufferFP16 {
			wgpuHandle, wErr := midBufs[0].WebGPUBuffer()
			if wErr != nil {
				t.Logf("%s mid WebGPUBuffer() returned: %v", label, wErr)
			} else {
				t.Logf("%s mid WebGPUBuffer() handle=%#x", label, wgpuHandle)
			}
		}

		// Stage A async -> pass midBufs directly into Stage B -> wait on Stage B.
		asyncA, rErrA := stageA.RunAsync(t.Context(), 0, inA, midBufs)
		if rErrA != nil {
			t.Fatalf("%s stageA.RunAsync: %v", label, rErrA)
		}
		asyncB, rErrB := stageB.RunAsync(t.Context(), 0, midBufs, outB)
		if rErrB != nil {
			t.Fatalf("%s stageB.RunAsync: %v", label, rErrB)
		}
		if asyncA || asyncB {
			if wErr := outB[0].Wait(-1); wErr != nil {
				t.Fatalf("%s outB[0].Wait: %v", label, wErr)
			}
		}

		hostOut, clErr := outB[0].CloneTo(env, BufferHostMemory)
		if clErr != nil {
			t.Fatalf("%s outB[0].CloneTo(host): %v", label, clErr)
		}
		defer func() { _ = hostOut.Close() }()

		got, sErr := hostOut.ReadSlice[float32]()
		if sErr != nil {
			t.Fatalf("%s hostOut.ReadSlice: %v", label, sErr)
		}
		// Double L2-normalization is idempotent (norm == 1.0).
		var sumSq float64
		for _, v := range got {
			sumSq += float64(v) * float64(v)
		}
		if math.Abs(sumSq-1.0) > 1e-3 {
			t.Fatalf("%s chained L2 norm^2 = %v, want ~1.0", label, sumSq)
		}
		t.Logf("%s chained L2 norm^2 = %.6f (asyncA=%v asyncB=%v)", label, sumSq, asyncA, asyncB)
	}

	runChain("CPU", AccelCPU)

	// 3. Real GPU WebGPU two-stage chaining using simple_add_dynamic_shape.tflite
	// (ADD is supported on the WebGPU delegate, unlike L2_NORMALIZATION).
	addPath := filepath.Join("..", "..", "testdata", "simple_add_dynamic_shape.tflite")
	addModel, addMErr := OpenModelFromFile(env, addPath)
	if addMErr != nil {
		t.Fatalf("OpenModelFromFile(add): %v", addMErr)
	}
	defer func() { _ = addModel.Close() }()

	gpuOpts, goErr := NewOptions(AccelGPU)
	if goErr != nil {
		t.Fatalf("GPU NewOptions: %v", goErr)
	}
	gpuA, gErrA := Compile(env, addModel, gpuOpts)
	if gErrA != nil {
		_ = gpuOpts.Close()
		t.Logf("GPU WebGPU unavailable on this host: %v", gErrA)
		return
	}
	gpuB, gErrB := Compile(env, addModel, gpuOpts)
	_ = gpuOpts.Close()
	if gErrB != nil {
		_ = gpuA.Close()
		t.Fatalf("GPU Compile stageB: %v", gErrB)
	}
	defer func() {
		_ = gpuB.Close()
		_ = gpuA.Close()
	}()

	dims := tensor.Shape{2, 2}
	for i := range 2 {
		if rErr := gpuA.ResizeInputNonStrict(0, i, dims); rErr != nil {
			t.Fatalf("gpuA.ResizeInputNonStrict(%d): %v", i, rErr)
		}
		if rErr := gpuB.ResizeInputNonStrict(0, i, dims); rErr != nil {
			t.Fatalf("gpuB.ResizeInputNonStrict(%d): %v", i, rErr)
		}
	}
	if _, lErr := gpuA.OutputLayouts(0, true); lErr != nil {
		t.Fatalf("gpuA.OutputLayouts: %v", lErr)
	}
	if _, lErr := gpuB.OutputLayouts(0, true); lErr != nil {
		t.Fatalf("gpuB.OutputLayouts: %v", lErr)
	}

	gInA, giErr := gpuA.CreateInputBuffers(0)
	if giErr != nil {
		t.Fatalf("gpuA.CreateInputBuffers: %v", giErr)
	}
	defer func() {
		for _, b := range gInA {
			_ = b.Close()
		}
	}()
	gMid, gmErr := gpuA.CreateOutputBuffers(0)
	if gmErr != nil {
		t.Fatalf("gpuA.CreateOutputBuffers: %v", gmErr)
	}
	defer func() {
		for _, b := range gMid {
			_ = b.Close()
		}
	}()
	gBias, gbErr := gpuB.CreateInputBuffer(0, 1)
	if gbErr != nil {
		t.Fatalf("gpuB.CreateInputBuffer(1): %v", gbErr)
	}
	defer func() { _ = gBias.Close() }()
	gOutB, goBErr := gpuB.CreateOutputBuffers(0)
	if goBErr != nil {
		t.Fatalf("gpuB.CreateOutputBuffers: %v", goBErr)
	}
	defer func() {
		for _, b := range gOutB {
			_ = b.Close()
		}
	}()

	if wErr := gInA[0].WriteSlice([]float32{1, 2, 3, 4}); wErr != nil {
		t.Fatalf("gInA[0].WriteSlice: %v", wErr)
	}
	if wErr := gInA[1].WriteSlice([]float32{10, 20, 30, 40}); wErr != nil {
		t.Fatalf("gInA[1].WriteSlice: %v", wErr)
	}
	if wErr := gBias.WriteSlice([]float32{100, 100, 100, 100}); wErr != nil {
		t.Fatalf("gBias.WriteSlice: %v", wErr)
	}

	bt, _ := gMid[0].Type()
	t.Logf("GPU ADD mid buffer type=%s", bt)
	if bt == BufferWebGPUBuffer || bt == BufferWebGPUBufferFP16 || bt == BufferWebGPUPacked {
		wgpuH, wErr := gMid[0].WebGPUBuffer()
		t.Logf("GPU ADD mid WebGPUBuffer()=(%#x, %v)", wgpuH, wErr)
	}

	asyncA, rErrA := gpuA.RunAsync(t.Context(), 0, gInA, gMid)
	if rErrA != nil {
		t.Fatalf("gpuA.RunAsync: %v", rErrA)
	}
	asyncB, rErrB := gpuB.RunAsync(t.Context(), 0, []*TensorBuffer{gMid[0], gBias}, gOutB)
	if rErrB != nil {
		t.Fatalf("gpuB.RunAsync: %v", rErrB)
	}
	if asyncA || asyncB {
		if wErr := gOutB[0].Wait(-1); wErr != nil {
			t.Fatalf("gOutB[0].Wait: %v", wErr)
		}
	}

	gpuHost, clErr := gOutB[0].CloneTo(env, BufferHostMemory)
	if clErr != nil {
		t.Fatalf("gOutB[0].CloneTo(host): %v", clErr)
	}
	defer func() { _ = gpuHost.Close() }()

	got, sErr := gpuHost.ReadSlice[float32]()
	if sErr != nil {
		t.Fatalf("gpuHost.ReadSlice: %v", sErr)
	}
	want := []float32{111, 122, 133, 144}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			t.Fatalf("GPU chained got[%d]=%v, want %v (full=%v)", i, got[i], want[i], got)
		}
	}
	t.Logf("GPU ADD chained result=%v (asyncA=%v asyncB=%v)", got, asyncA, asyncB)
}
