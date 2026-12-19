package litert

import (
	"fmt"
	"maps"
	"slices"
	"strings"
)

// IntelOpenVINOWildcardGraphIndex applies a GraphBackend override to every
// partition without an explicit per-graph entry.
const IntelOpenVINOWildcardGraphIndex = -1

// IntelOpenVINOGraphBackend selects the target OpenVINO device for a partition.
type IntelOpenVINOGraphBackend int

const (
	IntelOpenVINOGraphBackendCPU IntelOpenVINOGraphBackend = 0
	IntelOpenVINOGraphBackendGPU IntelOpenVINOGraphBackend = 1
	IntelOpenVINOGraphBackendNPU IntelOpenVINOGraphBackend = 2
)

// IntelOpenVINOPerformanceMode selects OpenVINO's optimization target.
type IntelOpenVINOPerformanceMode int

const (
	IntelOpenVINOPerformanceModeLatency              IntelOpenVINOPerformanceMode = 0
	IntelOpenVINOPerformanceModeThroughput           IntelOpenVINOPerformanceMode = 1
	IntelOpenVINOPerformanceModeCumulativeThroughput IntelOpenVINOPerformanceMode = 2
)

// IntelOpenVINOGraphOverride sets per-partition OpenVINO backend and config
// overrides. ConfigsMap is only valid for non-negative partition indices.
type IntelOpenVINOGraphOverride struct {
	GraphBackend *IntelOpenVINOGraphBackend
	ConfigsMap   map[string]string
}

// IntelOpenVINOOptions configures the Intel OpenVINO vendor plugin opaque
// payload ("intel_openvino").
type IntelOpenVINOOptions struct {
	PerformanceMode     *IntelOpenVINOPerformanceMode
	EnableWeightSharing *bool
	DumpOVIRDir         string
	ConfigsMap          map[string]string
	GraphOverrides      map[int]IntelOpenVINOGraphOverride
}

func (o IntelOpenVINOOptions) clone() IntelOpenVINOOptions {
	out := IntelOpenVINOOptions{
		PerformanceMode:     clonePtr(o.PerformanceMode),
		EnableWeightSharing: clonePtr(o.EnableWeightSharing),
		DumpOVIRDir:         o.DumpOVIRDir,
		ConfigsMap:          maps.Clone(o.ConfigsMap),
	}
	if len(o.GraphOverrides) > 0 {
		out.GraphOverrides = make(map[int]IntelOpenVINOGraphOverride, len(o.GraphOverrides))
		for idx, ov := range o.GraphOverrides {
			out.GraphOverrides[idx] = IntelOpenVINOGraphOverride{
				GraphBackend: clonePtr(ov.GraphBackend),
				ConfigsMap:   maps.Clone(ov.ConfigsMap),
			}
		}
	}
	return out
}

// Validate checks IntelOpenVINOOptions constraints matching LiteRT 2.5.0's C API.
func (o IntelOpenVINOOptions) Validate() error {
	if o.PerformanceMode != nil && (*o.PerformanceMode < IntelOpenVINOPerformanceModeLatency || *o.PerformanceMode > IntelOpenVINOPerformanceModeCumulativeThroughput) {
		return &Error{Op: "IntelOpenVINOOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid performance_mode %d", *o.PerformanceMode)}
	}
	if err := validateTOMLString("IntelOpenVINOOptions", "dump_ovir_dir", o.DumpOVIRDir); err != nil {
		return err
	}
	if err := validateStringMap("IntelOpenVINOOptions", "configs_map", o.ConfigsMap); err != nil {
		return err
	}
	for idx, ov := range o.GraphOverrides {
		if idx < IntelOpenVINOWildcardGraphIndex {
			return &Error{Op: "IntelOpenVINOOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("graph index %d must be >= %d", idx, IntelOpenVINOWildcardGraphIndex)}
		}
		if ov.GraphBackend != nil && (*ov.GraphBackend < IntelOpenVINOGraphBackendCPU || *ov.GraphBackend > IntelOpenVINOGraphBackendNPU) {
			return &Error{Op: "IntelOpenVINOOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid graph_backend %d for graph %d", *ov.GraphBackend, idx)}
		}
		if idx < 0 && len(ov.ConfigsMap) > 0 {
			return &Error{Op: "IntelOpenVINOOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("graph %d configs_map requires non-negative graph index", idx)}
		}
		if err := validateStringMap("IntelOpenVINOOptions", fmt.Sprintf("graph.%d.configs_map", idx), ov.ConfigsMap); err != nil {
			return err
		}
	}
	return nil
}

func validateStringMap(op, prefix string, m map[string]string) error {
	for k, v := range m {
		if err := validateTOMLKey(op, prefix, k); err != nil {
			return err
		}
		if err := validateTOMLString(op, prefix+"."+k, v); err != nil {
			return err
		}
	}
	return nil
}

func writeTOMLStringMap(b *strings.Builder, prefix string, m map[string]string) {
	if len(m) == 0 {
		return
	}
	keys := slices.Sorted(maps.Keys(m))
	for _, k := range keys {
		fmt.Fprintf(b, "%s.%s = %s\n", prefix, k, tomlQuote(m[k]))
	}
}

// ToTOML serializes IntelOpenVINOOptions using LiteRT's "intel_openvino" TOML schema.
func (o IntelOpenVINOOptions) ToTOML() (string, error) {
	if err := o.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLEnum(&b, "performance_mode", o.PerformanceMode)
	writeTOMLBool(&b, "enable_weight_sharing", o.EnableWeightSharing)
	writeTOMLString(&b, "dump_ovir_dir", o.DumpOVIRDir)
	writeTOMLStringMap(&b, "configs_map", o.ConfigsMap)

	if len(o.GraphOverrides) > 0 {
		indices := slices.Sorted(maps.Keys(o.GraphOverrides))
		for _, idx := range indices {
			ov := o.GraphOverrides[idx]
			if ov.GraphBackend != nil {
				fmt.Fprintf(&b, "graph.%d.graph_backend = %d\n", idx, int(*ov.GraphBackend))
			}
			writeTOMLStringMap(&b, fmt.Sprintf("graph.%d.configs_map", idx), ov.ConfigsMap)
		}
	}
	return b.String(), nil
}

// AddIntelOpenVINOOptions attaches validated Intel OpenVINO options under
// identifier "intel_openvino".
func (o *Options) AddIntelOpenVINOOptions(cfg IntelOpenVINOOptions) error {
	if !o.valid() {
		return ErrClosed
	}
	toml, err := cfg.ToTOML()
	if err != nil {
		return err
	}
	if toml == "" {
		return nil
	}
	return o.AddOpaqueOption("intel_openvino", toml)
}
