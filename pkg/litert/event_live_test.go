package litert

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/loader"
)

func TestLiveManagedEventAndBufferAttachment(t *testing.T) {
	libDir := os.Getenv(loader.EnvVar)
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live event tests")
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

	// Attempt managed event creation for sync fence fd (may be unsupported on
	// Windows or CPU-only builds; if supported, exercise Type/Signal/Wait/SetEvent).
	ev, err := NewManagedEvent(env, EventTypeSyncFenceFD)
	if err != nil {
		if !errors.Is(err, ErrUnsupported) && !errors.Is(err, ErrRuntimeFailure) && !errors.Is(err, ErrInvalidArgument) {
			t.Fatalf("NewManagedEvent(SyncFenceFD) unexpected error: %v", err)
		}
		t.Logf("NewManagedEvent(SyncFenceFD) unavailable on this runtime: %v", err)
	} else {
		defer func() { _ = ev.Close() }()
		typ, typErr := ev.Type()
		if typErr != nil {
			t.Fatalf("ev.Type(): %v", typErr)
		}
		t.Logf("created managed event type=%s", typ)

		modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
		model, mErr := OpenModelFromFile(env, modelPath)
		if mErr != nil {
			t.Fatalf("OpenModelFromFile: %v", mErr)
		}
		defer func() { _ = model.Close() }()

		opts, oErr := NewOptions(AccelCPU)
		if oErr != nil {
			t.Fatalf("NewOptions: %v", oErr)
		}
		defer func() { _ = opts.Close() }()
		cm, cErr := Compile(env, model, opts)
		if cErr != nil {
			t.Fatalf("Compile: %v", cErr)
		}
		defer func() { _ = cm.Close() }()

		buf, bErr := cm.CreateInputBuffer(0, 0)
		if bErr != nil {
			t.Fatalf("CreateInputBuffer: %v", bErr)
		}
		defer func() { _ = buf.Close() }()

		if sErr := buf.SetEvent(ev); sErr != nil {
			t.Fatalf("buf.SetEvent: %v", sErr)
		}
		if ev.Owned() {
			t.Fatal("expected ownership transfer after buf.SetEvent")
		}
		if cErr := buf.ClearEvent(); cErr != nil {
			t.Fatalf("buf.ClearEvent: %v", cErr)
		}
	}

	// Verify RunAsync output buffer Event() borrowed Close safety.
	modelPath := filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite")
	eng, err := Open(t.Context(), modelPath, WithLibDir(libDir))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	inBufs, err := cm.CreateInputBuffers(0)
	if err != nil {
		t.Fatalf("CreateInputBuffers: %v", err)
	}
	defer func() {
		for _, b := range inBufs {
			_ = b.Close()
		}
	}()
	outBufs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		t.Fatalf("CreateOutputBuffers: %v", err)
	}
	defer func() {
		for _, b := range outBufs {
			_ = b.Close()
		}
	}()

	async, err := cm.RunAsync(t.Context(), 0, inBufs, outBufs)
	if err != nil {
		t.Fatalf("RunAsync: %v", err)
	}
	if async {
		for _, ob := range outBufs {
			if wErr := ob.Wait(-1); wErr != nil {
				t.Fatalf("ob.Wait: %v", wErr)
			}
			bEv, evErr := ob.Event()
			if evErr != nil {
				t.Fatalf("ob.Event: %v", evErr)
			}
			if bEv != nil {
				if bEv.Owned() {
					t.Fatal("borrowed buffer event must not be owned")
				}
				if cErr := bEv.Close(); cErr != nil {
					t.Fatalf("borrowed Event.Close: %v", cErr)
				}
			}
		}
	}
}
