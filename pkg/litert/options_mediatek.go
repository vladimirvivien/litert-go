package litert

import (
	"fmt"
	"strings"
)

const (
	// MediaTekMinBoostHint is the minimum per-invocation NPU boost hint (power saving).
	MediaTekMinBoostHint int32 = 0
	// MediaTekMaxBoostHint is the maximum per-invocation NPU boost hint (peak frequency).
	MediaTekMaxBoostHint int32 = 100
)

// MediaTekNeuronSDKVersion selects the MediaTek Neuron SDK version.
type MediaTekNeuronSDKVersion int

const (
	MediaTekNeuronSDKVersion7 MediaTekNeuronSDKVersion = 0
	MediaTekNeuronSDKVersion8 MediaTekNeuronSDKVersion = 1
	MediaTekNeuronSDKVersion9 MediaTekNeuronSDKVersion = 2
)

// MediaTekPerformanceMode selects the MediaTek NeuronAdapter performance mode.
type MediaTekPerformanceMode int

const (
	MediaTekPerformanceLowPower         MediaTekPerformanceMode = 0
	MediaTekPerformanceFastSingleAnswer MediaTekPerformanceMode = 1
	MediaTekPerformanceSustainedSpeed   MediaTekPerformanceMode = 2
	MediaTekPerformanceTurboBoost       MediaTekPerformanceMode = 3
)

// MediaTekOptimizationHint is a bitmask of MediaTek APU optimization hints.
type MediaTekOptimizationHint int

const (
	MediaTekOptimizationNormal          MediaTekOptimizationHint = 0
	MediaTekOptimizationLowLatency      MediaTekOptimizationHint = 1 << 0
	MediaTekOptimizationDeepFusion      MediaTekOptimizationHint = 1 << 1
	MediaTekOptimizationBatchProcessing MediaTekOptimizationHint = 1 << 2
)

const mediaTekOptimizationMask = MediaTekOptimizationLowLatency |
	MediaTekOptimizationDeepFusion |
	MediaTekOptimizationBatchProcessing

// MediaTekOptions configures the MediaTek vendor plugin opaque payload
// ("mediatek"). BoostHint and PerformanceMode may also be supplied per
// invocation via WithRunOptions.
type MediaTekOptions struct {
	NeuronSDKVersion           *MediaTekNeuronSDKVersion
	GemmaCompilerOptimizations *bool
	OptionBundle               string
	OptionBundleDecode         string
	OptionBundlePrefill        string
	PerformanceMode            *MediaTekPerformanceMode
	L1CacheOptimizations       *bool
	OptimizationHint           *MediaTekOptimizationHint
	DisableDLADirRemoval       *bool
	UseGetSupportedOperations  *bool
	DLADir                     string
	AOTCompilationOptions      string
	BoostHint                  *int32
}

func (m MediaTekOptions) clone() MediaTekOptions {
	out := m
	out.NeuronSDKVersion = clonePtr(m.NeuronSDKVersion)
	out.GemmaCompilerOptimizations = clonePtr(m.GemmaCompilerOptimizations)
	out.PerformanceMode = clonePtr(m.PerformanceMode)
	out.L1CacheOptimizations = clonePtr(m.L1CacheOptimizations)
	out.OptimizationHint = clonePtr(m.OptimizationHint)
	out.DisableDLADirRemoval = clonePtr(m.DisableDLADirRemoval)
	out.UseGetSupportedOperations = clonePtr(m.UseGetSupportedOperations)
	out.BoostHint = clonePtr(m.BoostHint)
	return out
}

// Validate checks MediaTekOptions constraints matching LiteRT 2.5.0's C API.
func (m MediaTekOptions) Validate() error {
	if m.NeuronSDKVersion != nil && (*m.NeuronSDKVersion < MediaTekNeuronSDKVersion7 || *m.NeuronSDKVersion > MediaTekNeuronSDKVersion9) {
		return &Error{Op: "MediaTekOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid neuron_sdk_version %d", *m.NeuronSDKVersion)}
	}
	if m.PerformanceMode != nil && (*m.PerformanceMode < MediaTekPerformanceLowPower || *m.PerformanceMode > MediaTekPerformanceTurboBoost) {
		return &Error{Op: "MediaTekOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid performance_mode %d", *m.PerformanceMode)}
	}
	if m.OptimizationHint != nil && (*m.OptimizationHint&^mediaTekOptimizationMask) != 0 {
		return &Error{Op: "MediaTekOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid optimization_hint %d", *m.OptimizationHint)}
	}
	if m.BoostHint != nil && (*m.BoostHint < MediaTekMinBoostHint || *m.BoostHint > MediaTekMaxBoostHint) {
		return &Error{Op: "MediaTekOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("boost_hint %d must be in [%d, %d]", *m.BoostHint, MediaTekMinBoostHint, MediaTekMaxBoostHint)}
	}
	for _, kv := range []struct{ key, val string }{
		{"option_bundle", m.OptionBundle},
		{"option_bundle_decode", m.OptionBundleDecode},
		{"option_bundle_prefill", m.OptionBundlePrefill},
		{"mediatek_dla_dir", m.DLADir},
		{"aot_compilation_options", m.AOTCompilationOptions},
	} {
		if err := validateTOMLString("MediaTekOptions", kv.key, kv.val); err != nil {
			return err
		}
	}
	return nil
}

// ToTOML serializes MediaTekOptions using LiteRT's "mediatek" TOML schema.
func (m MediaTekOptions) ToTOML() (string, error) {
	if err := m.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	// Wire key matches upstream litert_mediatek_options.cc verbatim ("neron_sdk_version").
	writeTOMLEnum(&b, "neron_sdk_version", m.NeuronSDKVersion)
	writeTOMLBool(&b, "gemma_compiler_optimizations", m.GemmaCompilerOptimizations)
	writeTOMLString(&b, "option_bundle", m.OptionBundle)
	writeTOMLString(&b, "option_bundle_decode", m.OptionBundleDecode)
	writeTOMLString(&b, "option_bundle_prefill", m.OptionBundlePrefill)
	writeTOMLEnum(&b, "performance_mode", m.PerformanceMode)
	writeTOMLBool(&b, "l1_cache_optimizations", m.L1CacheOptimizations)
	writeTOMLEnum(&b, "optimization_hint", m.OptimizationHint)
	writeTOMLBool(&b, "disable_dla_dir_removal", m.DisableDLADirRemoval)
	writeTOMLBool(&b, "use_get_supported_operations", m.UseGetSupportedOperations)
	writeTOMLString(&b, "mediatek_dla_dir", m.DLADir)
	writeTOMLString(&b, "aot_compilation_options", m.AOTCompilationOptions)
	writeTOMLInt32(&b, "boost_hint", m.BoostHint)
	return b.String(), nil
}

// AddMediaTekOptions attaches validated MediaTek options under identifier
// "mediatek".
func (o *Options) AddMediaTekOptions(cfg MediaTekOptions) error {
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
	return o.AddOpaqueOption("mediatek", toml)
}
