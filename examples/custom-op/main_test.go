package main

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestAddCustomOpKernelValidation(t *testing.T) {
	k := &addCustomOpKernel{}
	if _, err := k.OutputLayouts(nil); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("OutputLayouts(nil) = %v, want ErrInvalidArgument", err)
	}
	if err := k.Run(nil, nil); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("Run(nil, nil) = %v, want ErrInvalidArgument", err)
	}
	if err := verifySum([]float32{1}, []float32{1, 2}, []float32{0, 0}); err == nil {
		t.Fatal("verifySum length mismatch succeeded, want error")
	}
	if err := verifySum([]float32{1, 9}, []float32{1, 2}, []float32{0, 0}); err == nil {
		t.Fatal("verifySum value mismatch succeeded, want error")
	}
}

func TestLiveCustomOpExample(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live custom-op example test")
	}
	if prof := litert.HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	modelPath := filepath.Join("..", "..", "testdata", "simple_model_custom_op.tflite")
	kernel := &addCustomOpKernel{}
	res, err := executeCustomOp(t.Context(), libDir, modelPath, 2, kernel)
	if err != nil {
		t.Fatalf("executeCustomOp: %v", err)
	}
	if res.poolRuns != 4 {
		t.Fatalf("poolRuns = %d, want 4", res.poolRuns)
	}
	if kernel.initCalls.Load() == 0 || kernel.layoutCalls.Load() == 0 || kernel.runCalls.Load() < 5 || kernel.closeCalls.Load() == 0 {
		t.Fatalf("unexpected callback counts: init=%d layout=%d run=%d close=%d",
			kernel.initCalls.Load(), kernel.layoutCalls.Load(), kernel.runCalls.Load(), kernel.closeCalls.Load())
	}
}
