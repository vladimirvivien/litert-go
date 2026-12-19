package litert

import (
	"errors"
	"strings"
	"testing"
)

func TestMediaTekOptionsTOML(t *testing.T) {
	empty, err := (MediaTekOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}

	const wantHint = MediaTekOptimizationLowLatency | MediaTekOptimizationBatchProcessing
	hint := wantHint
	opts := MediaTekOptions{
		NeuronSDKVersion:           new(MediaTekNeuronSDKVersion9),
		GemmaCompilerOptimizations: new(true),
		OptionBundle:               "custom-bundle",
		OptionBundleDecode:         "decode-bundle",
		OptionBundlePrefill:        "prefill-bundle",
		PerformanceMode:            new(MediaTekPerformanceSustainedSpeed),
		L1CacheOptimizations:       new(true),
		OptimizationHint:           &hint,
		DisableDLADirRemoval:       new(false),
		UseGetSupportedOperations:  new(true),
		DLADir:                     "/data/local/tmp/dla",
		AOTCompilationOptions:      "--opt-level=3",
		BoostHint:                  new(int32(50)),
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`neron_sdk_version = 2`,
		`gemma_compiler_optimizations = true`,
		`option_bundle = "custom-bundle"`,
		`option_bundle_decode = "decode-bundle"`,
		`option_bundle_prefill = "prefill-bundle"`,
		`performance_mode = 2`,
		`l1_cache_optimizations = true`,
		`optimization_hint = 5`,
		`disable_dla_dir_removal = false`,
		`use_get_supported_operations = true`,
		`mediatek_dla_dir = "/data/local/tmp/dla"`,
		`aot_compilation_options = "--opt-level=3"`,
		`boost_hint = 50`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in TOML:\n%s", want, got)
		}
	}

	for _, boundary := range []int32{MediaTekMinBoostHint, MediaTekMaxBoostHint} {
		if _, bErr := (MediaTekOptions{BoostHint: new(boundary)}).ToTOML(); bErr != nil {
			t.Errorf("boost_hint %d should be valid, got %v", boundary, bErr)
		}
	}

	cloned := opts.clone()
	*opts.BoostHint = 99
	*opts.NeuronSDKVersion = MediaTekNeuronSDKVersion7
	*opts.OptimizationHint = MediaTekOptimizationNormal
	if *cloned.BoostHint != 50 || *cloned.NeuronSDKVersion != MediaTekNeuronSDKVersion9 || *cloned.OptimizationHint != wantHint {
		t.Fatalf("clone did not isolate pointers: %+v", cloned)
	}
}

func TestMediaTekOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts MediaTekOptions
	}{
		{"sdk version low", MediaTekOptions{NeuronSDKVersion: new(MediaTekNeuronSDKVersion(-1))}},
		{"sdk version high", MediaTekOptions{NeuronSDKVersion: new(MediaTekNeuronSDKVersion(3))}},
		{"perf mode low", MediaTekOptions{PerformanceMode: new(MediaTekPerformanceMode(-1))}},
		{"perf mode high", MediaTekOptions{PerformanceMode: new(MediaTekPerformanceMode(4))}},
		{"opt hint negative", MediaTekOptions{OptimizationHint: new(MediaTekOptimizationHint(-1))}},
		{"opt hint unknown bit", MediaTekOptions{OptimizationHint: new(MediaTekOptimizationHint(1 << 3))}},
		{"boost hint low", MediaTekOptions{BoostHint: new(int32(-1))}},
		{"boost hint high", MediaTekOptions{BoostHint: new(int32(101))}},
		{"bundle quote", MediaTekOptions{OptionBundle: `a"b`}},
		{"decode bundle newline", MediaTekOptions{OptionBundleDecode: "a\nb"}},
		{"prefill bundle cr", MediaTekOptions{OptionBundlePrefill: "a\rb"}},
		{"dla dir nul", MediaTekOptions{DLADir: "a\x00b"}},
		{"aot opts quote", MediaTekOptions{AOTCompilationOptions: `--x="1"`}},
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
	if err := nilOpts.AddMediaTekOptions(MediaTekOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Options got %v, want ErrClosed", err)
	}
}
