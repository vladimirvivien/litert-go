package litert

import (
	"encoding/base64"
	"errors"
	"testing"
)

func TestGoogleTensorOptionsTOML(t *testing.T) {
	empty, err := (GoogleTensorOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}

	rawProto := "op\x00filter\n\"bytes\""
	rawExtra := "extra\x01payload"
	opts := GoogleTensorOptions{
		FloatTruncationType:            new(GoogleTensorFloatTruncationBFloat16),
		Int64ToInt32Truncation:         new(true),
		OutputDir:                      "/tmp/gt_out",
		DumpOpTimings:                  new(true),
		EnableLargeModelSupport:        new(true),
		Enable4BitCompilation:          new(true),
		ShardingIntensity:              new(GoogleTensorShardingExtensive),
		EnableDynamicRangeQuantization: new(false),
		PerformanceMode:                new(GoogleTensorPerformanceBurst),
		OpFiltersProto:                 rawProto,
		ExtraOptionsPath:               "/tmp/extra.pb",
		ExtraOptions:                   rawExtra,
		InputCoherency: map[GoogleTensorTensorKey]bool{
			{Signature: "serving_default", Tensor: "b"}: false,
			{Signature: "serving_default", Tensor: "a"}: true,
			{Signature: "alpha", Tensor: "x"}:           true,
		},
		OutputCoherency: map[GoogleTensorTensorKey]bool{
			{Signature: "serving_default", Tensor: "out"}: true,
		},
	}

	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	want := "float_truncation_type = 2\n" +
		"int64_to_int32_truncation = true\n" +
		`output_dir = "/tmp/gt_out"` + "\n" +
		"dump_op_timings = true\n" +
		"enable_large_model_support = true\n" +
		"enable_four_bit_compilation = true\n" +
		"sharding_intensity = 2\n" +
		"enable_dynamic_range_quantization = false\n" +
		"performance_mode = 5\n" +
		`op_filters_proto = "` + base64.StdEncoding.EncodeToString([]byte(rawProto)) + "\"\n" +
		`extra_options_path = "/tmp/extra.pb"` + "\n" +
		`extra_options = "` + base64.StdEncoding.EncodeToString([]byte(rawExtra)) + "\"\n" +
		"input_coherency_alpha:x = true\n" +
		"input_coherency_serving_default:a = true\n" +
		"input_coherency_serving_default:b = false\n" +
		"output_coherency_serving_default:out = true\n"
	if got != want {
		t.Fatalf("ToTOML mismatch:\ngot:\n%s\nwant:\n%s", got, want)
	}

	if _, sErr := (GoogleTensorOptions{ShardingIntensity: new(GoogleTensorShardingUnspecified)}).ToTOML(); sErr != nil {
		t.Fatalf("ShardingUnspecified should be valid, got %v", sErr)
	}

	cloned := opts.clone()
	*opts.PerformanceMode = GoogleTensorPerformancePowerSaver
	opts.InputCoherency[GoogleTensorTensorKey{Signature: "alpha", Tensor: "x"}] = false
	opts.OutputCoherency[GoogleTensorTensorKey{Signature: "serving_default", Tensor: "out"}] = false
	if *cloned.PerformanceMode != GoogleTensorPerformanceBurst ||
		!cloned.InputCoherency[GoogleTensorTensorKey{Signature: "alpha", Tensor: "x"}] ||
		!cloned.OutputCoherency[GoogleTensorTensorKey{Signature: "serving_default", Tensor: "out"}] {
		t.Fatalf("clone did not isolate fields: %+v", cloned)
	}
}

func TestGoogleTensorOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts GoogleTensorOptions
	}{
		{"trunc low", GoogleTensorOptions{FloatTruncationType: new(GoogleTensorTruncationType(-1))}},
		{"trunc high", GoogleTensorOptions{FloatTruncationType: new(GoogleTensorTruncationType(4))}},
		{"sharding low", GoogleTensorOptions{ShardingIntensity: new(GoogleTensorShardingIntensity(-2))}},
		{"sharding high", GoogleTensorOptions{ShardingIntensity: new(GoogleTensorShardingIntensity(4))}},
		{"perf low", GoogleTensorOptions{PerformanceMode: new(GoogleTensorPerformanceMode(-1))}},
		{"perf high", GoogleTensorOptions{PerformanceMode: new(GoogleTensorPerformanceMode(6))}},
		{"output dir quote", GoogleTensorOptions{OutputDir: `a"b`}},
		{"extra path newline", GoogleTensorOptions{ExtraOptionsPath: "a\nb"}},
		{"input empty tensor", GoogleTensorOptions{InputCoherency: map[GoogleTensorTensorKey]bool{{Signature: "s", Tensor: ""}: true}}},
		{"input sig colon", GoogleTensorOptions{InputCoherency: map[GoogleTensorTensorKey]bool{{Signature: "a:b", Tensor: "t"}: true}}},
		{"input key space", GoogleTensorOptions{InputCoherency: map[GoogleTensorTensorKey]bool{{Signature: "a b", Tensor: "t"}: true}}},
		{"output key equals", GoogleTensorOptions{OutputCoherency: map[GoogleTensorTensorKey]bool{{Signature: "s", Tensor: "a=b"}: true}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tc.opts.ToTOML()
			if !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("got err=%v, want ErrInvalidArgument", err)
			}
		})
	}

	var nilOpts *Options
	if err := nilOpts.AddGoogleTensorOptions(GoogleTensorOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Options got %v, want ErrClosed", err)
	}
}
