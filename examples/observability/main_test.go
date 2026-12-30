package main

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestLiveObservabilityExample(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live observability example test")
	}
	if prof := litert.HandleProfile(); prof != nil {
		before := prof.Count()
		t.Cleanup(func() {
			if after := prof.Count(); after != before {
				t.Errorf("native handle leak detected: before=%d after=%d", before, after)
			}
		})
	}

	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
	if err := executeObservability(t.Context(), libDir, modelPath, 0); err != nil {
		t.Fatalf("executeObservability: %v", err)
	}
}
