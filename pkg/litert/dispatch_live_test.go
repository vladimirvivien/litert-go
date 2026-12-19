package litert

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestLiveDispatchTableAndDirectParity(t *testing.T) {
	if os.Getenv(loader.EnvVar) == "" {
		t.Skipf("%s not set; skipping live dispatch-table parity test", loader.EnvVar)
	}
	lib, libDir, err := loader.Load("")
	if err != nil {
		t.Fatalf("loader.Load: %v", err)
	}

	dispatchSyms := capi.NewLibrarySymbols(lib)
	if dispatchSyms.BindingMode() != capi.BindingModeDispatchTable {
		t.Fatalf("expected BindingModeDispatchTable on LiteRT 2.5.0+, got %v", dispatchSyms.BindingMode())
	}
	directSyms := capi.NewDirectLibrarySymbols(lib)
	if directSyms.BindingMode() != capi.BindingModeDirect {
		t.Fatalf("expected BindingModeDirect, got %v", directSyms.BindingMode())
	}

	dispatchABI, err := runtimeABIVersion(dispatchSyms)
	if err != nil {
		t.Fatalf("dispatch runtimeABIVersion: %v", err)
	}
	directABI, err := runtimeABIVersion(directSyms)
	if err != nil {
		t.Fatalf("direct runtimeABIVersion: %v", err)
	}
	if dispatchABI == "" || dispatchABI != directABI {
		t.Fatalf("ABI version mismatch: dispatch=%q direct=%q", dispatchABI, directABI)
	}

	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
	runWithSyms := func(name string, syms *capi.Symbols, checkAccels bool) ([]float32, DelegationMetrics) {
		t.Helper()
		env, envErr := newEnvironmentWithSymbols(syms, EnvStringOption(EnvRuntimeLibraryDir, libDir))
		if envErr != nil {
			t.Fatalf("%s newEnvironmentWithSymbols: %v", name, envErr)
		}
		defer func() { _ = env.Close() }()

		if checkAccels {
			accels, accErr := env.Accelerators()
			if accErr != nil {
				t.Fatalf("%s env.Accelerators: %v", name, accErr)
			}
			if len(accels) == 0 {
				t.Fatalf("%s env.Accelerators returned empty slice", name)
			}
			var foundCPU bool
			for _, a := range accels {
				if a.HardwareSupport&AccelCPU != 0 {
					foundCPU = true
				}
				t.Logf("%s accelerator: %s", name, a.String())
			}
			if !foundCPU {
				t.Fatalf("%s expected at least one CPU accelerator, got %+v", name, accels)
			}
		}

		model, mErr := OpenModelFromFile(env, modelPath)
		if mErr != nil {
			t.Fatalf("%s OpenModelFromFile: %v", name, mErr)
		}
		defer func() { _ = model.Close() }()

		opts, oErr := newOptionsWithSymbols(syms, AccelCPU)
		if oErr != nil {
			t.Fatalf("%s newOptionsWithSymbols: %v", name, oErr)
		}
		cm, cErr := Compile(env, model, opts)
		_ = opts.Close()
		if cErr != nil {
			t.Fatalf("%s Compile: %v", name, cErr)
		}
		defer func() { _ = cm.Close() }()

		inBufs, inErr := cm.CreateInputBuffers(0)
		if inErr != nil {
			t.Fatalf("%s CreateInputBuffers: %v", name, inErr)
		}
		defer closeBuffers(inBufs)
		outBufs, outErr := cm.CreateOutputBuffers(0)
		if outErr != nil {
			t.Fatalf("%s CreateOutputBuffers: %v", name, outErr)
		}
		defer closeBuffers(outBufs)

		inData := make([]float32, 768)
		for i := range inData {
			inData[i] = 2.0
		}
		if wErr := inBufs[0].WriteSlice(inData); wErr != nil {
			t.Fatalf("%s WriteSlice: %v", name, wErr)
		}
		if rErr := cm.Run(context.Background(), 0, inBufs, outBufs); rErr != nil {
			t.Fatalf("%s Run: %v", name, rErr)
		}
		res, rdErr := outBufs[0].ReadSlice[float32]()
		if rdErr != nil {
			t.Fatalf("%s ReadSlice: %v", name, rdErr)
		}
		dm, dmErr := cm.DelegationMetrics()
		if dmErr != nil {
			t.Fatalf("%s DelegationMetrics: %v", name, dmErr)
		}
		return res, dm
	}

	dispatchOut, dispatchDM := runWithSyms("dispatch", dispatchSyms, true)
	directOut, directDM := runWithSyms("direct", directSyms, false)

	if len(dispatchOut) != len(directOut) || len(dispatchOut) != 768 {
		t.Fatalf("output lengths dispatch=%d direct=%d, want 768", len(dispatchOut), len(directOut))
	}
	expected := float32(1.0 / math.Sqrt(768))
	for i := range dispatchOut {
		if math.Abs(float64(dispatchOut[i]-directOut[i])) > 1e-6 || math.Abs(float64(dispatchOut[i]-expected)) > 1e-4 {
			t.Fatalf("output[%d] mismatch: dispatch=%g direct=%g expected=%g", i, dispatchOut[i], directOut[i], expected)
		}
	}
	if dispatchDM.TotalNodeCount != directDM.TotalNodeCount || len(dispatchDM.Accelerators) != len(directDM.Accelerators) {
		t.Fatalf("delegation metrics mismatch: dispatch=%+v direct=%+v", dispatchDM, directDM)
	}
}
