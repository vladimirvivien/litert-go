package main

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestLiveModelChainExample(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live model-chain example test")
	}
	if prof := litert.HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	modelPath := filepath.Join("..", "..", "testdata", "simple_add_dynamic_shape.tflite")
	want := []float32{111, 122, 133, 144}

	res, err := executeChain(t.Context(), libDir, modelPath, false)
	if err != nil {
		t.Fatalf("executeChain(CPU): %v", err)
	}
	if len(res.output) != len(want) {
		t.Fatalf("CPU output len = %d, want %d", len(res.output), len(want))
	}
	for i := range want {
		if math.Abs(float64(res.output[i]-want[i])) > 1e-4 {
			t.Fatalf("CPU output[%d] = %v, want %v", i, res.output[i], want[i])
		}
	}

	gpuRes, gpuErr := executeChain(t.Context(), libDir, modelPath, true)
	if gpuErr != nil {
		t.Fatalf("executeChain(GPU): %v", gpuErr)
	}
	t.Logf("GPU chain accel=%s fallback=%v midType=%s asyncA=%v asyncB=%v webgpu=%#x",
		gpuRes.accel, gpuRes.fellBack, gpuRes.midType, gpuRes.asyncA, gpuRes.asyncB, gpuRes.webgpuHandle)
}
