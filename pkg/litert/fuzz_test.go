package litert_test

import (
	"slices"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func clampFuzzString(s string, maxLen int) string {
	if len(s) > maxLen {
		return s[:maxLen]
	}
	return s
}

func assertValidTOMLWire(t *testing.T, name, tomlStr string) {
	t.Helper()
	if tomlStr == "" {
		return
	}
	if strings.ContainsRune(tomlStr, '\r') || strings.ContainsRune(tomlStr, '\x00') {
		t.Fatalf("%s ToTOML emitted CR or NUL byte: %q", name, tomlStr)
	}
	trimmed := strings.TrimSuffix(tomlStr, "\n")
	for line := range strings.SplitSeq(trimmed, "\n") {
		key, _, ok := strings.Cut(line, " = ")
		if !ok {
			t.Fatalf("%s ToTOML emitted malformed line without \" = \": %q", name, line)
		}
		if key == "" || strings.ContainsAny(key, "=\n\r \t#\x00") {
			t.Fatalf("%s ToTOML emitted invalid key %q in line %q", name, key, line)
		}
	}
}

// FuzzStringTensorCodec fuzzes TFLite/LiteRT dynamic string tensor encoding and
// decoding for panic freedom and round-trip fidelity.
func FuzzStringTensorCodec(f *testing.F) {
	f.Add([]byte{}, "", "")
	f.Add([]byte{0, 0, 0, 0, 8, 0, 0, 0}, "hello", "world")
	f.Add([]byte{0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0}, "", "utf8-✓")
	f.Add([]byte{1, 0, 0, 0, 12, 0, 0, 0, 17, 0, 0, 0, 'h', 'e', 'l', 'l', 'o'}, "a\x00b", "c\nd")

	if seed, err := litert.EncodeStringTensor([]string{"alpha", "", "gamma"}); err == nil {
		f.Add(seed, "alpha", "gamma")
	}

	f.Fuzz(func(t *testing.T, data []byte, s1, s2 string) {
		if vals, err := litert.DecodeStringTensor(data); err == nil && len(vals) <= 64 {
			reencoded, encErr := litert.EncodeStringTensor(vals)
			if encErr != nil {
				t.Fatalf("EncodeStringTensor failed after valid decode (%d items): %v", len(vals), encErr)
			}
			roundtrip, decErr := litert.DecodeStringTensor(reencoded)
			if decErr != nil {
				t.Fatalf("DecodeStringTensor failed on reencoded payload: %v", decErr)
			}
			if !slices.Equal(roundtrip, vals) {
				t.Fatalf("string tensor round-trip mismatch: got %q, want %q", roundtrip, vals)
			}
		}

		if len(s1)+len(s2) <= 4096 {
			in := []string{s1, s2}
			wantSize, szErr := litert.EncodedStringTensorSize(in)
			if szErr != nil {
				t.Fatalf("EncodedStringTensorSize failed: %v", szErr)
			}
			encoded, encErr := litert.EncodeStringTensor(in)
			if encErr != nil {
				t.Fatalf("EncodeStringTensor failed: %v", encErr)
			}
			if len(encoded) != wantSize {
				t.Fatalf("EncodeStringTensor len=%d, want %d", len(encoded), wantSize)
			}
			dst := make([]byte, wantSize)
			written, intoErr := litert.EncodeStringTensorInto(dst, in)
			if intoErr != nil || written != wantSize || !slices.Equal(dst, encoded) {
				t.Fatalf("EncodeStringTensorInto mismatch: written=%d want=%d err=%v", written, wantSize, intoErr)
			}
			got, decErr := litert.DecodeStringTensor(encoded)
			if decErr != nil {
				t.Fatalf("DecodeStringTensor failed on freshly encoded values: %v", decErr)
			}
			if !slices.Equal(got, in) {
				t.Fatalf("encode/decode mismatch: got %q, want %q", got, in)
			}
		}
	})
}

// FuzzOptionsTOML fuzzes validation and TOML wire serialization across all
// nine LiteRT option structs.
func FuzzOptionsTOML(f *testing.F) {
	f.Add("delegate", "cache_key", "custom_val", int32(1), 0, true)
	f.Add("builtin", "foo\"bar", "baz\nqux", int32(-1), 2, false)
	f.Add("reference", "a;b", "c\rd", int32(50), -1, true)
	f.Add("", "sig", "tensor", int32(101), 3, false)
	f.Add("invalid", "key=1", "val\x00", int32(0), 99, true)

	f.Fuzz(func(t *testing.T, s1, s2, s3 string, n1 int32, n2 int, b1 bool) {
		s1 = clampFuzzString(s1, 256)
		s2 = clampFuzzString(s2, 256)
		s3 = clampFuzzString(s3, 256)

		check := func(name string, fn func() (string, error)) {
			out, err := fn()
			if err != nil {
				return
			}
			assertValidTOMLWire(t, name, out)
		}

		var flags uint32
		if n1 >= 0 {
			flags = uint32(n1)
		}
		check("CPUOptions", func() (string, error) {
			return litert.CPUOptions{
				KernelMode:                  litert.CPUKernelMode(s1),
				EnableYNNPACK:               &b1,
				NumThreads:                  n2,
				Flags:                       &flags,
				HintSingleDelegate:          &b1,
				WeightCachePath:             s2,
				YNNPACKStaticShape:          &b1,
				YNNPACKFastMath:             &b1,
				YNNPACKConsistentArithmetic: &b1,
				YNNPACKNoExcessPrecision:    &b1,
			}.ToTOML()
		})

		gpuBackend := litert.GPUBackend(n2)
		gpuPrecision := litert.GPUPrecision(n2)
		gpuPriority := litert.GPUPriority(n2)
		gpuWait := litert.GPUWaitType(n2)
		gpuStorage := litert.GPUBufferStorageType(n2)
		check("GPUOptions", func() (string, error) {
			return litert.GPUOptions{
				Backend:                     &gpuBackend,
				Precision:                   &gpuPrecision,
				Priority:                    &gpuPriority,
				WaitType:                    &gpuWait,
				BufferStorageType:           &gpuStorage,
				ConstantTensorsSharing:      &b1,
				SerializationDir:            s1,
				ModelCacheKey:               s2,
				PreferredDeviceSubstr:       s3,
				ExternalTensorPatterns:      []string{s1, s2},
				BufferStorageTensorPatterns: []string{s2, s3},
				KernelBatchSize:             &n2,
				EnableMetalResidencySet:     &b1,
				UseMetalArgumentBuffers:     &b1,
			}.ToTOML()
		})

		errMode := litert.ErrorReporterMode(n2)
		check("RuntimeOptions", func() (string, error) {
			return litert.RuntimeOptions{
				EnableProfiling:                &b1,
				ErrorReporterMode:              &errMode,
				CompressQuantizationZeroPoints: &b1,
				DisableDelegateClustering:      &b1,
				SelectedSignatures:             []string{s1, s2},
			}.ToTOML()
		})

		partStrat := litert.PartitionStrategy(n2)
		check("CompilerOptions", func() (string, error) {
			return litert.CompilerOptions{
				PartitionStrategy:        &partStrat,
				MaxPartitions:            &n2,
				RejectPartialCompilation: &b1,
				PositionalInputShapes: []litert.PositionalInputShape{
					{Signature: s1, Dims: []int32{n1, 4}},
				},
				TensorInputShapes: []litert.NamedInputShape{
					{Signature: s1, Name: s2, Dims: []int32{1, n1}},
				},
				SignatureInputShapes: []litert.NamedInputShape{
					{Signature: s1, Name: s3, Dims: []int32{n1}},
				},
				ShapeSpecializations: []litert.ShapeSpecialization{
					{SourceSignature: s1, NewSignature: s2, InputName: s3, Dims: []int32{n1}},
				},
			}.ToTOML()
		})

		coreAIUnit := litert.AppleCoreAIComputeUnit(n2)
		check("AppleCoreAIOptions", func() (string, error) {
			return litert.AppleCoreAIOptions{
				ComputeUnit:            &coreAIUnit,
				ModelCacheDir:          s1,
				KeepModelCache:         &b1,
				UseRuntimeOwnedBuffers: &b1,
				UseBorrowedIO:          &b1,
			}.ToTOML()
		})

		ovPerf := litert.IntelOpenVINOPerformanceMode(n2)
		ovBackend := litert.IntelOpenVINOGraphBackend(n2)
		check("IntelOpenVINOOptions", func() (string, error) {
			return litert.IntelOpenVINOOptions{
				PerformanceMode:     &ovPerf,
				EnableWeightSharing: &b1,
				DumpOVIRDir:         s1,
				ConfigsMap:          map[string]string{s2: s3},
				GraphOverrides: map[int]litert.IntelOpenVINOGraphOverride{
					n2: {
						GraphBackend: &ovBackend,
						ConfigsMap:   map[string]string{s2: s3},
					},
				},
			}.ToTOML()
		})

		qLog := litert.QualcommLogLevel(n2)
		qProf := litert.QualcommProfiling(n2)
		qBackend := litert.QualcommBackend(n2)
		qHTP := litert.QualcommHTPPerformanceMode(n2)
		qOpt := litert.QualcommOptimizationLevel(n2)
		check("QualcommOptions", func() (string, error) {
			return litert.QualcommOptions{
				LogLevel:           &qLog,
				Profiling:          &qProf,
				Backend:            &qBackend,
				HTPPerformanceMode: &qHTP,
				OptimizationLevel:  &qOpt,
				DumpTensorIDs:      []int32{n1},
				TensorDumpDir:      s1,
				IRJsonDir:          s2,
				QNNLibDir:          s3,
				CustomOpPackage: &litert.QualcommCustomOpPackage{
					Name:                s1,
					InterfaceProvider:   s2,
					CompilePackagePath:  s3,
					DispatchPackagePath: s1,
					Target:              s2,
				},
			}.ToTOML()
		})

		mtkSDK := litert.MediaTekNeuronSDKVersion(n2)
		mtkPerf := litert.MediaTekPerformanceMode(n2)
		mtkHint := litert.MediaTekOptimizationHint(n2)
		check("MediaTekOptions", func() (string, error) {
			return litert.MediaTekOptions{
				NeuronSDKVersion:           &mtkSDK,
				GemmaCompilerOptimizations: &b1,
				OptionBundle:               s1,
				DLADir:                     s2,
				AOTCompilationOptions:      s3,
				PerformanceMode:            &mtkPerf,
				OptimizationHint:           &mtkHint,
				BoostHint:                  &n1,
			}.ToTOML()
		})

		gtTrunc := litert.GoogleTensorTruncationType(n2)
		gtShard := litert.GoogleTensorShardingIntensity(n2)
		gtPerf := litert.GoogleTensorPerformanceMode(n2)
		check("GoogleTensorOptions", func() (string, error) {
			return litert.GoogleTensorOptions{
				FloatTruncationType:   &gtTrunc,
				Enable4BitCompilation: &b1,
				OutputDir:             s1,
				ShardingIntensity:     &gtShard,
				PerformanceMode:       &gtPerf,
				OpFiltersProto:        s2,
				ExtraOptionsPath:      s3,
				ExtraOptions:          s1,
				InputCoherency: map[litert.GoogleTensorTensorKey]bool{
					{Signature: s1, Tensor: s2}: b1,
				},
				OutputCoherency: map[litert.GoogleTensorTensorKey]bool{
					{Signature: s2, Tensor: s3}: b1,
				},
			}.ToTOML()
		})
	})
}
