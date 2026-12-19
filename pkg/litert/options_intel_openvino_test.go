package litert

import (
	"errors"
	"testing"
)

func TestIntelOpenVINOOptionsTOML(t *testing.T) {
	empty, err := (IntelOpenVINOOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}

	opts := IntelOpenVINOOptions{
		PerformanceMode:     new(IntelOpenVINOPerformanceModeThroughput),
		EnableWeightSharing: new(false),
		DumpOVIRDir:         `C:\cache\ovir`,
		ConfigsMap: map[string]string{
			"Z_KEY": "",
			"A_KEY": "VALUE",
		},
		GraphOverrides: map[int]IntelOpenVINOGraphOverride{
			IntelOpenVINOWildcardGraphIndex: {
				GraphBackend: new(IntelOpenVINOGraphBackendGPU),
			},
			1: {
				GraphBackend: new(IntelOpenVINOGraphBackendNPU),
				ConfigsMap: map[string]string{
					"INFERENCE_PRECISION_HINT": "f16",
					"CACHE_DIR":                "/tmp/ov",
				},
			},
			0: {
				GraphBackend: new(IntelOpenVINOGraphBackendCPU),
			},
		},
	}

	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	want := "performance_mode = 1\n" +
		"enable_weight_sharing = false\n" +
		`dump_ovir_dir = "C:\cache\ovir"` + "\n" +
		`configs_map.A_KEY = "VALUE"` + "\n" +
		`configs_map.Z_KEY = ""` + "\n" +
		"graph.-1.graph_backend = 1\n" +
		"graph.0.graph_backend = 0\n" +
		"graph.1.graph_backend = 2\n" +
		`graph.1.configs_map.CACHE_DIR = "/tmp/ov"` + "\n" +
		`graph.1.configs_map.INFERENCE_PRECISION_HINT = "f16"` + "\n"
	if got != want {
		t.Fatalf("ToTOML mismatch:\ngot:\n%s\nwant:\n%s", got, want)
	}

	cloned := opts.clone()
	*opts.PerformanceMode = IntelOpenVINOPerformanceModeLatency
	opts.ConfigsMap["A_KEY"] = "MUTATED"
	*opts.GraphOverrides[1].GraphBackend = IntelOpenVINOGraphBackendCPU
	opts.GraphOverrides[1].ConfigsMap["CACHE_DIR"] = "/mutated"
	if *cloned.PerformanceMode != IntelOpenVINOPerformanceModeThroughput ||
		cloned.ConfigsMap["A_KEY"] != "VALUE" ||
		*cloned.GraphOverrides[1].GraphBackend != IntelOpenVINOGraphBackendNPU ||
		cloned.GraphOverrides[1].ConfigsMap["CACHE_DIR"] != "/tmp/ov" {
		t.Fatalf("clone did not isolate nested fields: %+v", cloned)
	}
}

func TestIntelOpenVINOOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts IntelOpenVINOOptions
	}{
		{"perf mode low", IntelOpenVINOOptions{PerformanceMode: new(IntelOpenVINOPerformanceMode(-1))}},
		{"perf mode high", IntelOpenVINOOptions{PerformanceMode: new(IntelOpenVINOPerformanceMode(3))}},
		{"dump dir quote", IntelOpenVINOOptions{DumpOVIRDir: `bad"dir`}},
		{"empty configs key", IntelOpenVINOOptions{ConfigsMap: map[string]string{"": "v"}}},
		{"configs key space", IntelOpenVINOOptions{ConfigsMap: map[string]string{"A B": "v"}}},
		{"configs key equals", IntelOpenVINOOptions{ConfigsMap: map[string]string{"A=B": "v"}}},
		{"configs key hash", IntelOpenVINOOptions{ConfigsMap: map[string]string{"A#B": "v"}}},
		{"configs val newline", IntelOpenVINOOptions{ConfigsMap: map[string]string{"K": "a\nb"}}},
		{"graph index below wildcard", IntelOpenVINOOptions{GraphOverrides: map[int]IntelOpenVINOGraphOverride{-2: {GraphBackend: new(IntelOpenVINOGraphBackendCPU)}}}},
		{"graph backend low", IntelOpenVINOOptions{GraphOverrides: map[int]IntelOpenVINOGraphOverride{0: {GraphBackend: new(IntelOpenVINOGraphBackend(-1))}}}},
		{"graph backend high", IntelOpenVINOOptions{GraphOverrides: map[int]IntelOpenVINOGraphOverride{0: {GraphBackend: new(IntelOpenVINOGraphBackend(3))}}}},
		{"wildcard configs map rejected", IntelOpenVINOOptions{GraphOverrides: map[int]IntelOpenVINOGraphOverride{IntelOpenVINOWildcardGraphIndex: {ConfigsMap: map[string]string{"K": "V"}}}}},
		{"graph configs bad key", IntelOpenVINOOptions{GraphOverrides: map[int]IntelOpenVINOGraphOverride{0: {ConfigsMap: map[string]string{"bad\tkey": "V"}}}}},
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
	if err := nilOpts.AddIntelOpenVINOOptions(IntelOpenVINOOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("nil Options got %v, want ErrClosed", err)
	}
}
