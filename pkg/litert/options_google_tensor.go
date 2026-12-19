package litert

import (
	"cmp"
	"encoding/base64"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// GoogleTensorTruncationType selects floating-point truncation for Google Tensor.
type GoogleTensorTruncationType int

const (
	GoogleTensorFloatTruncationAuto     GoogleTensorTruncationType = 0
	GoogleTensorFloatTruncationNone     GoogleTensorTruncationType = 1
	GoogleTensorFloatTruncationBFloat16 GoogleTensorTruncationType = 2
	GoogleTensorFloatTruncationHalf     GoogleTensorTruncationType = 3
)

// GoogleTensorShardingIntensity selects tensor sharding aggressiveness.
type GoogleTensorShardingIntensity int

const (
	GoogleTensorShardingUnspecified GoogleTensorShardingIntensity = -1
	GoogleTensorShardingMinimal     GoogleTensorShardingIntensity = 0
	GoogleTensorShardingModerate    GoogleTensorShardingIntensity = 1
	GoogleTensorShardingExtensive   GoogleTensorShardingIntensity = 2
	GoogleTensorShardingMaximum     GoogleTensorShardingIntensity = 3
)

// GoogleTensorPerformanceMode selects the Google Tensor performance mode.
type GoogleTensorPerformanceMode int

const (
	GoogleTensorPerformanceExtremePowerSaver    GoogleTensorPerformanceMode = 0
	GoogleTensorPerformancePowerSaver           GoogleTensorPerformanceMode = 1
	GoogleTensorPerformanceBalanced             GoogleTensorPerformanceMode = 2
	GoogleTensorPerformanceHighPerformance      GoogleTensorPerformanceMode = 3
	GoogleTensorPerformanceSustainedPerformance GoogleTensorPerformanceMode = 4
	GoogleTensorPerformanceBurst                GoogleTensorPerformanceMode = 5
)

// GoogleTensorTensorKey identifies a tensor within a model signature for
// coherency preferences.
type GoogleTensorTensorKey struct {
	Signature string
	Tensor    string
}

// GoogleTensorOptions configures the Google Tensor vendor plugin opaque payload
// ("google_tensor").
type GoogleTensorOptions struct {
	FloatTruncationType            *GoogleTensorTruncationType
	Int64ToInt32Truncation         *bool
	OutputDir                      string
	DumpOpTimings                  *bool
	EnableLargeModelSupport        *bool
	Enable4BitCompilation          *bool
	ShardingIntensity              *GoogleTensorShardingIntensity
	EnableDynamicRangeQuantization *bool
	PerformanceMode                *GoogleTensorPerformanceMode
	OpFiltersProto                 string
	ExtraOptionsPath               string
	ExtraOptions                   string
	InputCoherency                 map[GoogleTensorTensorKey]bool
	OutputCoherency                map[GoogleTensorTensorKey]bool
}

func (g GoogleTensorOptions) clone() GoogleTensorOptions {
	out := g
	out.FloatTruncationType = clonePtr(g.FloatTruncationType)
	out.Int64ToInt32Truncation = clonePtr(g.Int64ToInt32Truncation)
	out.DumpOpTimings = clonePtr(g.DumpOpTimings)
	out.EnableLargeModelSupport = clonePtr(g.EnableLargeModelSupport)
	out.Enable4BitCompilation = clonePtr(g.Enable4BitCompilation)
	out.ShardingIntensity = clonePtr(g.ShardingIntensity)
	out.EnableDynamicRangeQuantization = clonePtr(g.EnableDynamicRangeQuantization)
	out.PerformanceMode = clonePtr(g.PerformanceMode)
	out.InputCoherency = maps.Clone(g.InputCoherency)
	out.OutputCoherency = maps.Clone(g.OutputCoherency)
	return out
}

// Validate checks GoogleTensorOptions constraints matching LiteRT 2.5.0's C API.
func (g GoogleTensorOptions) Validate() error {
	if g.FloatTruncationType != nil && (*g.FloatTruncationType < GoogleTensorFloatTruncationAuto || *g.FloatTruncationType > GoogleTensorFloatTruncationHalf) {
		return &Error{Op: "GoogleTensorOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid float_truncation_type %d", *g.FloatTruncationType)}
	}
	if g.ShardingIntensity != nil && (*g.ShardingIntensity < GoogleTensorShardingUnspecified || *g.ShardingIntensity > GoogleTensorShardingMaximum) {
		return &Error{Op: "GoogleTensorOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid sharding_intensity %d", *g.ShardingIntensity)}
	}
	if g.PerformanceMode != nil && (*g.PerformanceMode < GoogleTensorPerformanceExtremePowerSaver || *g.PerformanceMode > GoogleTensorPerformanceBurst) {
		return &Error{Op: "GoogleTensorOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid performance_mode %d", *g.PerformanceMode)}
	}
	if err := validateTOMLString("GoogleTensorOptions", "output_dir", g.OutputDir); err != nil {
		return err
	}
	if err := validateTOMLString("GoogleTensorOptions", "extra_options_path", g.ExtraOptionsPath); err != nil {
		return err
	}
	if err := validateCoherencyMap("input_coherency_", g.InputCoherency); err != nil {
		return err
	}
	return validateCoherencyMap("output_coherency_", g.OutputCoherency)
}

func validateCoherencyMap(prefix string, m map[GoogleTensorTensorKey]bool) error {
	for key := range m {
		if key.Tensor == "" {
			return &Error{Op: "GoogleTensorOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("%s tensor name cannot be empty", prefix)}
		}
		if strings.ContainsRune(key.Signature, ':') {
			return &Error{Op: "GoogleTensorOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("%s signature %q cannot contain ':'", prefix, key.Signature)}
		}
		if err := validateTOMLKey("GoogleTensorOptions", prefix, prefix+key.Signature+":"+key.Tensor); err != nil {
			return err
		}
	}
	return nil
}

func writeCoherencyMap(b *strings.Builder, prefix string, m map[GoogleTensorTensorKey]bool) {
	if len(m) == 0 {
		return
	}
	keys := slices.Collect(maps.Keys(m))
	slices.SortFunc(keys, func(a, c GoogleTensorTensorKey) int {
		if d := cmp.Compare(a.Signature, c.Signature); d != 0 {
			return d
		}
		return cmp.Compare(a.Tensor, c.Tensor)
	})
	for _, k := range keys {
		fmt.Fprintf(b, "%s%s:%s = %t\n", prefix, k.Signature, k.Tensor, m[k])
	}
}

// ToTOML serializes GoogleTensorOptions using LiteRT's "google_tensor" TOML schema.
func (g GoogleTensorOptions) ToTOML() (string, error) {
	if err := g.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLEnum(&b, "float_truncation_type", g.FloatTruncationType)
	writeTOMLBool(&b, "int64_to_int32_truncation", g.Int64ToInt32Truncation)
	writeTOMLString(&b, "output_dir", g.OutputDir)
	writeTOMLBool(&b, "dump_op_timings", g.DumpOpTimings)
	writeTOMLBool(&b, "enable_large_model_support", g.EnableLargeModelSupport)
	writeTOMLBool(&b, "enable_four_bit_compilation", g.Enable4BitCompilation)
	writeTOMLEnum(&b, "sharding_intensity", g.ShardingIntensity)
	writeTOMLBool(&b, "enable_dynamic_range_quantization", g.EnableDynamicRangeQuantization)
	writeTOMLEnum(&b, "performance_mode", g.PerformanceMode)
	if g.OpFiltersProto != "" {
		writeTOMLString(&b, "op_filters_proto", base64.StdEncoding.EncodeToString([]byte(g.OpFiltersProto)))
	}
	writeTOMLString(&b, "extra_options_path", g.ExtraOptionsPath)
	if g.ExtraOptions != "" {
		writeTOMLString(&b, "extra_options", base64.StdEncoding.EncodeToString([]byte(g.ExtraOptions)))
	}
	writeCoherencyMap(&b, "input_coherency_", g.InputCoherency)
	writeCoherencyMap(&b, "output_coherency_", g.OutputCoherency)
	return b.String(), nil
}

// AddGoogleTensorOptions attaches validated Google Tensor options under
// identifier "google_tensor".
func (o *Options) AddGoogleTensorOptions(cfg GoogleTensorOptions) error {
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
	return o.AddOpaqueOption("google_tensor", toml)
}
