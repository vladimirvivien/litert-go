package litert

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestClosedAndZeroValueGuards(t *testing.T) {
	var env *Environment
	if err := env.Close(); err != nil {
		t.Fatalf("nil Environment.Close: %v", err)
	}
	if err := (&Environment{}).AddOptions(false, EnvIntOption(EnvMinLoggerSeverity, 1)); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}

	var opts *Options
	if err := opts.Close(); err != nil {
		t.Fatalf("nil Options.Close: %v", err)
	}
	if err := (&Options{}).SetHardwareAccelerators(AccelCPU); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}

	var model *Model
	if err := model.Close(); err != nil {
		t.Fatalf("nil Model.Close: %v", err)
	}
	if _, err := (&Model{}).NumSignatures(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}

	var buf *TensorBuffer
	if err := buf.Close(); err != nil {
		t.Fatalf("nil TensorBuffer.Close: %v", err)
	}
	if _, err := (&TensorBuffer{}).Size(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if _, err := (&TensorBuffer{}).PackedSize(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if err := buf.WriteBytes(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil WriteBytes(nil): expected ErrClosed, got %v", err)
	}
	if err := (&TensorBuffer{}).ReadBytes(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed ReadBytes(nil): expected ErrClosed, got %v", err)
	}

	var cm *CompiledModel
	if err := cm.Close(); err != nil {
		t.Fatalf("nil CompiledModel.Close: %v", err)
	}
	if err := (&CompiledModel{}).Run(context.Background(), 0, nil, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if _, err := (&CompiledModel{}).FullyAccelerated(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if _, err := (&CompiledModel{}).NonCPUFullyAccelerated(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if err := (&CompiledModel{}).ResizeInput(0, 0, []int32{1}); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if _, err := (&CompiledModel{}).InputBufferRequirements(0, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}
	if err := (&Profiler{}).Start(); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}

	var runner *Runner
	if err := runner.Close(); err != nil {
		t.Fatalf("nil Runner.Close: %v", err)
	}
	if runner.Signature() != nil {
		t.Fatalf("nil Runner.Signature should be nil")
	}
	if _, err := runner.ParsedMetadata(); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Runner.ParsedMetadata: expected ErrClosed, got %v", err)
	}
	if err := (&Runner{}).Run(context.Background()); !errors.Is(err, ErrClosed) {
		t.Fatalf("expected ErrClosed, got %v", err)
	}

	// Closed guards for buffer views, tensors, and by-name constructors.
	if err := buf.ViewRead(func([]float32) error { return nil }); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil ViewRead: expected ErrClosed, got %v", err)
	}
	if err := buf.ViewWrite(func([]float32) error { return nil }); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil ViewWrite: expected ErrClosed, got %v", err)
	}
	if err := buf.ViewBytesRead(func([]byte) error { return nil }); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil ViewBytesRead: expected ErrClosed, got %v", err)
	}
	if err := (&TensorBuffer{}).ViewBytesWrite(nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed ViewBytesWrite: expected ErrClosed, got %v", err)
	}
	if err := buf.WriteTensor(tensor.From1D([]float32{1})); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil WriteTensor: expected ErrClosed, got %v", err)
	}
	if _, err := buf.ReadTensor[float32](); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil ReadTensor: expected ErrClosed, got %v", err)
	}
	if _, err := (&CompiledModel{}).CreateInputBuffer(0, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("CreateInputBuffer closed: %v", err)
	}
	if _, err := (&CompiledModel{}).CreateOutputBuffers(0); !errors.Is(err, ErrClosed) {
		t.Fatalf("CreateOutputBuffers closed: %v", err)
	}
	if _, err := (&CompiledModel{}).CreateInputBufferByName("", "x"); !errors.Is(err, ErrClosed) {
		t.Fatalf("CreateInputBufferByName closed: %v", err)
	}
	if _, err := (&CompiledModel{}).Signature("x"); !errors.Is(err, ErrClosed) {
		t.Fatalf("Signature closed: %v", err)
	}

	// AllocHostBuffer validation guards.
	if _, err := AllocHostBuffer[float32](0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("AllocHostBuffer(0): expected ErrInvalidArgument, got %v", err)
	}
	if _, err := AllocHostBuffer[float32](-1, 4); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("AllocHostBuffer(-1, 4): expected ErrInvalidArgument, got %v", err)
	}
	if _, err := AllocHostBuffer[float32](1<<30, 1<<30, 2); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("AllocHostBuffer overflow: expected ErrInvalidArgument, got %v", err)
	}
}

func TestPartialInitRollbackAndDoubleClose(t *testing.T) {
	var created, destroyed atomic.Int32

	createOptsCB := purego.NewCallback(func(out *uintptr) uintptr {
		created.Add(1)
		*out = 0x1234
		return 0
	})
	setAccelFailCB := purego.NewCallback(func(_ uintptr, _ uintptr) uintptr {
		return uintptr(StatusErrorInvalidArgument)
	})
	destroyOptsCB := purego.NewCallback(func(_ uintptr) uintptr {
		destroyed.Add(1)
		return 0
	})

	prep := func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtCreateOptions":
			return ffi.Fun{Addr: createOptsCB, Cif: &cif}, nil
		case "LiteRtSetOptionsHardwareAccelerators":
			return ffi.Fun{Addr: setAccelFailCB, Cif: &cif}, nil
		case "LiteRtDestroyOptions":
			return ffi.Fun{Addr: destroyOptsCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed")
		}
	}

	syms := capi.NewSymbols(prep)
	if _, err := newOptionsWithSymbols(syms, AccelCPU); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
	if created.Load() != 1 || destroyed.Load() != 1 {
		t.Fatalf("partial init leaked Options handle: created=%d destroyed=%d", created.Load(), destroyed.Load())
	}

	// Verify double-Close invokes native destructor only once.
	setAccelOkCB := purego.NewCallback(func(_ uintptr, _ uintptr) uintptr { return 0 })
	symsOK := capi.NewSymbols(func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		if name == "LiteRtSetOptionsHardwareAccelerators" {
			var cif ffi.Cif
			_ = ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...)
			return ffi.Fun{Addr: setAccelOkCB, Cif: &cif}, nil
		}
		return prep(name, ret, args...)
	})
	o, err := newOptionsWithSymbols(symsOK, AccelCPU)
	if err != nil {
		t.Fatalf("newOptionsWithSymbols: %v", err)
	}
	if err := o.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := o.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if destroyed.Load() != 2 {
		t.Fatalf("expected destroy count 2, got %d", destroyed.Load())
	}
}

func TestHostBufferAlignmentValidation(t *testing.T) {
	syms := capi.NewSymbols(func(string, *ffi.Type, ...*ffi.Type) (ffi.Fun, error) {
		return ffi.Fun{}, errors.New("unused")
	})
	raw := make([]byte, 128)
	// Force unaligned slice start.
	off := 1
	if uintptr(unsafe.Pointer(&raw[1]))%HostMemoryAlignment == 0 {
		off = 2
	}
	unaligned := raw[off:]
	_, err := newHostBufferWithSymbols(syms, TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{4}}, unaligned)
	if !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for unaligned host buffer, got %v", err)
	}
}

func TestWithDefaultRuntimeLibraryDir(t *testing.T) {
	orig := []EnvOption{EnvIntOption(EnvMinLoggerSeverity, int64(LogWarning))}

	if got := withDefaultRuntimeLibraryDir(orig, ""); len(got) != 1 || got[0] != orig[0] {
		t.Fatalf("empty runtimeDir modified opts: got %+v", got)
	}

	gotNil := withDefaultRuntimeLibraryDir(nil, "/opt/litert/2.5.0")
	if len(gotNil) != 1 || gotNil[0].Tag != EnvRuntimeLibraryDir || gotNil[0].StrVal != "/opt/litert/2.5.0" {
		t.Fatalf("nil opts with runtimeDir: got %+v", gotNil)
	}

	gotPrepended := withDefaultRuntimeLibraryDir(orig, "/opt/litert/2.5.0")
	if len(gotPrepended) != 2 || gotPrepended[0].Tag != EnvRuntimeLibraryDir || gotPrepended[0].StrVal != "/opt/litert/2.5.0" || gotPrepended[1] != orig[0] {
		t.Fatalf("prepend runtimeDir: got %+v", gotPrepended)
	}
	if len(orig) != 1 || orig[0].Tag != EnvMinLoggerSeverity {
		t.Fatalf("caller slice mutated: %+v", orig)
	}

	explicit := []EnvOption{
		EnvIntOption(EnvMinLoggerSeverity, int64(LogError)),
		EnvStringOption(EnvRuntimeLibraryDir, "/custom/dir"),
	}
	gotExplicit := withDefaultRuntimeLibraryDir(explicit, "/opt/litert/2.5.0")
	if len(gotExplicit) != 2 || gotExplicit[1].Tag != EnvRuntimeLibraryDir || gotExplicit[1].StrVal != "/custom/dir" {
		t.Fatalf("explicit EnvRuntimeLibraryDir was overridden: got %+v", gotExplicit)
	}
}

func TestShouldFallbackToCPU(t *testing.T) {
	wrap := func(sentinel error) error {
		return &Error{Op: "LiteRtCreateCompiledModel", Sentinel: sentinel}
	}
	cases := []struct {
		name  string
		accel Accelerator
		err   error
		want  bool
	}{
		{"hybrid_runtime_failure", AccelGPU | AccelCPU, wrap(ErrRuntimeFailure), true},
		{"hybrid_unsupported", AccelGPU | AccelCPU, wrap(ErrUnsupported), true},
		{"hybrid_compilation", AccelGPU | AccelCPU, wrap(ErrCompilation), true},
		{"strict_gpu_runtime_failure", AccelGPU, wrap(ErrRuntimeFailure), false},
		{"cpu_only_runtime_failure", AccelCPU, wrap(ErrRuntimeFailure), false},
		{"hybrid_invalid_arg", AccelGPU | AccelCPU, wrap(ErrInvalidArgument), false},
		{"hybrid_cancelled", AccelGPU | AccelCPU, wrap(ErrCancelled), false},
		{"hybrid_closed", AccelGPU | AccelCPU, wrap(ErrClosed), false},
		{"hybrid_invalid_flatbuffer", AccelGPU | AccelCPU, wrap(ErrInvalidFlatbuffer), false},
		{"hybrid_nil", AccelGPU | AccelCPU, nil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := shouldFallbackToCPU(tc.accel, tc.err); got != tc.want {
				t.Fatalf("shouldFallbackToCPU(%v, %v) = %v, want %v", tc.accel, tc.err, got, tc.want)
			}
		})
	}
}
