package litert

import (
	"errors"
	"strings"
	"testing"
)

func TestAppleCoreAIOptionsTOML(t *testing.T) {
	empty, err := (AppleCoreAIOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}

	opts := AppleCoreAIOptions{
		ComputeUnit:            new(AppleCoreAIComputeUnitNeuralEngine),
		ModelCacheDir:          "/var/cache/coreai",
		KeepModelCache:         new(true),
		UseRuntimeOwnedBuffers: new(false),
		UseBorrowedIO:          new(true),
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`compute_unit = 3`,
		`model_cache_directory = "/var/cache/coreai"`,
		`keep_model_cache = true`,
		`use_runtime_owned_buffers = false`,
		`use_borrowed_io = true`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in TOML:\n%s", want, got)
		}
	}

	cloned := opts.clone()
	*opts.ComputeUnit = AppleCoreAIComputeUnitCPU
	*opts.KeepModelCache = false
	*opts.UseRuntimeOwnedBuffers = true
	*opts.UseBorrowedIO = false
	if *cloned.ComputeUnit != AppleCoreAIComputeUnitNeuralEngine || !*cloned.KeepModelCache || *cloned.UseRuntimeOwnedBuffers || !*cloned.UseBorrowedIO {
		t.Fatalf("clone did not isolate pointers: %+v", cloned)
	}
}

func TestAppleCoreAIOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts AppleCoreAIOptions
	}{
		{"compute unit low", AppleCoreAIOptions{ComputeUnit: new(AppleCoreAIComputeUnit(-1))}},
		{"compute unit high", AppleCoreAIOptions{ComputeUnit: new(AppleCoreAIComputeUnit(4))}},
		{"cache dir quote", AppleCoreAIOptions{ModelCacheDir: `bad"dir`}},
		{"cache dir newline", AppleCoreAIOptions{ModelCacheDir: "bad\ndir"}},
		{"cache dir cr", AppleCoreAIOptions{ModelCacheDir: "bad\rdir"}},
		{"cache dir nul", AppleCoreAIOptions{ModelCacheDir: "bad\x00dir"}},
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
	if err := nilOpts.AddAppleCoreAIOptions(AppleCoreAIOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Options got %v, want ErrClosed", err)
	}
}
