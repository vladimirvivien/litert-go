package litert

import (
	"slices"
	"strings"
	"testing"
)

func TestCPUOptionsTOML(t *testing.T) {
	opts := CPUOptions{
		KernelMode:                  KernelDelegate,
		EnableYNNPACK:               new(true),
		NumThreads:                  4,
		Flags:                       new(uint32(1)),
		HintSingleDelegate:          new(true),
		WeightCachePath:             `C:\cache\xnn.bin`,
		YNNPACKStaticShape:          new(true),
		YNNPACKFastMath:             new(false),
		YNNPACKConsistentArithmetic: new(true),
		YNNPACKNoExcessPrecision:    new(true),
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`kernel_mode = "delegate"`,
		`enable_ynnpack = true`,
		`num_threads = 4`,
		`flags = 1`,
		`hint_fully_delegated_to_single_delegate = true`,
		`weight_cache_file_path = "C:\cache\xnn.bin"`,
		`ynnpack_static_shape = true`,
		`ynnpack_fast_math = false`,
		`ynnpack_consistent_arithmetic = true`,
		`ynnpack_no_excess_precision = true`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in TOML:\n%s", want, got)
		}
	}

	badFDAndPath := CPUOptions{WeightCachePath: "/tmp/a", WeightCacheFileDesc: new(3)}
	if _, err := badFDAndPath.ToTOML(); err == nil {
		t.Fatal("expected error when both WeightCachePath and WeightCacheFileDesc are set")
	}
	if _, err := (CPUOptions{NumThreads: -1}).ToTOML(); err == nil {
		t.Fatal("expected error for negative NumThreads")
	}
	if _, err := (CPUOptions{KernelMode: "invalid"}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid KernelMode")
	}
	if _, err := (CPUOptions{KernelMode: "xnnpack"}).ToTOML(); err == nil {
		t.Fatal("expected error for removed xnnpack kernel mode alias")
	}
	for _, bad := range []string{`bad"quote`, "bad\nline", "bad\rline", "bad\x00nul"} {
		if _, err := (CPUOptions{WeightCachePath: bad}).ToTOML(); err == nil {
			t.Errorf("expected error for invalid WeightCachePath %q", bad)
		}
	}
}

func TestGPUOptionsTOML(t *testing.T) {
	opts := GPUOptions{
		Backend:                         new(GPUBackendWebGPU),
		Precision:                       new(GPUPrecisionFP16WithFP32Accum),
		ConstantTensorsSharing:          new(true),
		InfiniteFloatCapping:            new(true),
		SerializationDir:                `C:\cache\gpu`,
		ModelCacheKey:                   "mobilenet_v2",
		SerializeProgramCache:           new(true),
		SerializeExternalTensors:        new(true),
		ExternalTensorPatterns:          []string{"state_", "hidden_"},
		BufferStorageTensorPatterns:     []string{"kv_cache_"},
		NumStepsCommandBufferPrep:       new(2),
		EnableMetalResidencySet:         new(true),
		UseIRModel:                      new(true),
		EnableFastTuning:                new(false),
		EnableOpProfiling:               new(true),
		EnableOpProfilingDetailedReport: new(true),
		DebugDelegatePartition:          new(true),
		DebugFirstDelegateNodeIndex:     new(1),
		DebugLastDelegateNodeIndex:      new(10),
		PartitionOnly:                   new(true),
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`backend = 2`,
		`precision = 3`,
		`enable_constant_tensors_sharing = true`,
		`enable_infinite_float_capping = true`,
		`serialization_dir = "C:\cache\gpu"`,
		`model_cache_key = "mobilenet_v2"`,
		`serialize_program_cache = true`,
		`serialize_external_tensors = true`,
		`external_tensor_patterns = ["state_", "hidden_"]`,
		`buffer_storage_tensor_patterns = ["kv_cache_"]`,
		`num_steps_of_command_buffer_preparations = 2`,
		`enable_metal_residency_set = true`,
		`use_ir_model = true`,
		`enable_fast_tuning = false`,
		`enable_op_profiling = true`,
		`enable_op_profiling_detailed_report = true`,
		`debug_delegate_partition = true`,
		`debug_first_delegate_node_index = 1`,
		`debug_last_delegate_node_index = 10`,
		`partition_only = true`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in GPU TOML:\n%s", want, got)
		}
	}

	if _, err := (GPUOptions{Precision: new(GPUPrecision(4))}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid Precision")
	}
	if _, err := (GPUOptions{KernelBatchSize: new(-1)}).ToTOML(); err == nil {
		t.Fatal("expected error for negative KernelBatchSize")
	}
	if _, err := (GPUOptions{Priority: new(GPUPriority(99))}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid Priority")
	}
	if _, err := (GPUOptions{WaitType: new(GPUWaitType(-1))}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid WaitType")
	}
	if _, err := (GPUOptions{BufferStorageType: new(GPUBufferStorageType(99))}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid BufferStorageType")
	}
	if _, err := (GPUOptions{NumThreadsToUpload: new(-1)}).ToTOML(); err == nil {
		t.Fatal("expected error for negative NumThreadsToUpload")
	}
	if _, err := (GPUOptions{NumThreadsToCompile: new(-1)}).ToTOML(); err == nil {
		t.Fatal("expected error for negative NumThreadsToCompile")
	}
	if _, err := (GPUOptions{DebugFirstDelegateNodeIndex: new(-1)}).ToTOML(); err == nil {
		t.Fatal("expected error for negative DebugFirstDelegateNodeIndex")
	}
	if _, err := (GPUOptions{DebugLastDelegateNodeIndex: new(-1)}).ToTOML(); err == nil {
		t.Fatal("expected error for negative DebugLastDelegateNodeIndex")
	}
	if _, err := (GPUOptions{DebugFirstDelegateNodeIndex: new(5), DebugLastDelegateNodeIndex: new(2)}).ToTOML(); err == nil {
		t.Fatal("expected error when DebugFirstDelegateNodeIndex > DebugLastDelegateNodeIndex")
	}
	if _, err := (GPUOptions{BufferStorageTensorPatterns: []string{"bad\"pat"}}).ToTOML(); err == nil {
		t.Fatal("expected error for invalid quote in BufferStorageTensorPatterns")
	}
}

func TestRuntimeOptionsTOML(t *testing.T) {
	opts := RuntimeOptions{
		EnableProfiling:                new(true),
		ErrorReporterMode:              new(ErrorReporterBuffer),
		CompressQuantizationZeroPoints: new(true),
		DisableDelegateClustering:      new(false),
		SelectedSignatures:             []string{"prefill", "decode"},
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`enable_profiling = true`,
		`error_reporter_mode = 2`,
		`compress_quantization_zero_points = true`,
		`disable_delegate_clustering = false`,
		`selected_signature_keys = ["prefill", "decode"]`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in Runtime TOML:\n%s", want, got)
		}
	}

	if _, err := (RuntimeOptions{SelectedSignatures: []string{""}}).ToTOML(); err == nil {
		t.Fatal("expected error for empty SelectedSignatures entry")
	}
	if _, err := (RuntimeOptions{SelectedSignatures: []string{"dup", "dup"}}).ToTOML(); err == nil {
		t.Fatal("expected error for duplicate SelectedSignatures entry")
	}
	if _, err := (RuntimeOptions{SelectedSignatures: []string{"bad\nkey"}}).ToTOML(); err == nil {
		t.Fatal("expected error for newline in SelectedSignatures entry")
	}
}

func TestOpenConfigCloneAndNPUDirOptions(t *testing.T) {
	cfg := openConfig{
		gpuOpts: GPUOptions{
			BufferStorageTensorPatterns: []string{"buf_a"},
		},
		runtimeOpts: RuntimeOptions{
			SelectedSignatures: []string{"sig_a"},
		},
		compilerOpts: CompilerOptions{
			PositionalInputShapes: []PositionalInputShape{{Signature: "sig_a", Dims: []int32{1, 16}}},
			TensorInputShapes:     []NamedInputShape{{Signature: "sig_a", Name: "t0", Dims: []int32{1, 8}}},
			SignatureInputShapes:  []NamedInputShape{{Signature: "sig_a", Name: "x", Dims: []int32{1, 4}}},
			ShapeSpecializations:  []ShapeSpecialization{{SourceSignature: "sig_a", NewSignature: "sig_16", InputName: "x", Dims: []int32{1, 16}}},
		},
	}
	WithDispatchLibraryDir("/opt/dispatch").applyOpen(&cfg)
	WithCompilerPluginLibraryDir("/opt/plugins").applyOpen(&cfg)

	cloned := cfg.clone()
	cfg.gpuOpts.BufferStorageTensorPatterns[0] = "mutated"
	cfg.runtimeOpts.SelectedSignatures[0] = "mutated"
	cfg.compilerOpts.PositionalInputShapes[0].Dims[1] = 999
	cfg.compilerOpts.TensorInputShapes[0].Dims[1] = 999
	cfg.compilerOpts.SignatureInputShapes[0].Dims[1] = 999
	cfg.compilerOpts.ShapeSpecializations[0].Dims[1] = 999

	if cloned.gpuOpts.BufferStorageTensorPatterns[0] != "buf_a" {
		t.Fatalf("BufferStorageTensorPatterns not cloned: %v", cloned.gpuOpts.BufferStorageTensorPatterns)
	}
	if cloned.runtimeOpts.SelectedSignatures[0] != "sig_a" {
		t.Fatalf("SelectedSignatures not cloned: %v", cloned.runtimeOpts.SelectedSignatures)
	}
	if cloned.compilerOpts.PositionalInputShapes[0].Dims[1] != 16 ||
		cloned.compilerOpts.TensorInputShapes[0].Dims[1] != 8 ||
		cloned.compilerOpts.SignatureInputShapes[0].Dims[1] != 4 ||
		cloned.compilerOpts.ShapeSpecializations[0].Dims[1] != 16 {
		t.Fatalf("CompilerOptions dims not deep-cloned: %+v", cloned.compilerOpts)
	}

	envOpts := buildEnvOptions(&cfg)
	var gotDispatch, gotPlugin string
	for _, eo := range envOpts {
		switch eo.Tag {
		case EnvDispatchLibraryDir:
			gotDispatch = eo.StrVal
		case EnvCompilerPluginLibraryDir:
			gotPlugin = eo.StrVal
		}
	}
	if gotDispatch != "/opt/dispatch" || gotPlugin != "/opt/plugins" {
		t.Fatalf("buildEnvOptions dispatch=%q plugin=%q, want /opt/dispatch & /opt/plugins", gotDispatch, gotPlugin)
	}
	if !slices.Equal(cloned.gpuOpts.BufferStorageTensorPatterns, []string{"buf_a"}) {
		t.Fatalf("unexpected cloned patterns: %v", cloned.gpuOpts.BufferStorageTensorPatterns)
	}
}
