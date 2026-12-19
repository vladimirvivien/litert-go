package litert_test

import (
	"context"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func TestLiveAccelerators(t *testing.T) {
	requireLiveRuntime(t)

	eng, err := litert.Open(context.Background(), testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	engAccels, err := eng.Accelerators()
	if err != nil {
		t.Fatalf("eng.Accelerators: %v", err)
	}
	envAccels, err := eng.Environment().Accelerators()
	if err != nil {
		t.Fatalf("env.Accelerators: %v", err)
	}
	if len(engAccels) == 0 || len(engAccels) != len(envAccels) {
		t.Fatalf("accelerators mismatch: eng=%+v env=%+v", engAccels, envAccels)
	}

	var hasCPU bool
	for i, a := range engAccels {
		t.Logf("accelerator[%d]: %s", i, a.String())
		if a.HardwareSupport&litert.AccelCPU != 0 {
			hasCPU = true
		}
		if a.Index != envAccels[i].Index || a.HardwareSupport != envAccels[i].HardwareSupport || a.Name != envAccels[i].Name || a.Version != envAccels[i].Version {
			t.Fatalf("accelerator[%d] mismatch: eng=%+v env=%+v", i, a, envAccels[i])
		}
	}
	if !hasCPU {
		t.Fatalf("expected CPU accelerator support in %+v", engAccels)
	}
}
