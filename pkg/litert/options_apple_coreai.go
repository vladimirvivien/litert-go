package litert

import (
	"fmt"
	"strings"
)

// AppleCoreAIComputeUnit selects the preferred compute unit for Apple CoreAI
// model specialization.
type AppleCoreAIComputeUnit int

const (
	AppleCoreAIComputeUnitAuto         AppleCoreAIComputeUnit = 0
	AppleCoreAIComputeUnitCPU          AppleCoreAIComputeUnit = 1
	AppleCoreAIComputeUnitGPU          AppleCoreAIComputeUnit = 2
	AppleCoreAIComputeUnitNeuralEngine AppleCoreAIComputeUnit = 3
)

// AppleCoreAIOptions configures the Apple CoreAI vendor plugin opaque payload
// ("apple_coreai").
type AppleCoreAIOptions struct {
	ComputeUnit            *AppleCoreAIComputeUnit
	ModelCacheDir          string
	KeepModelCache         *bool
	UseRuntimeOwnedBuffers *bool
	UseBorrowedIO          *bool
}

func (a AppleCoreAIOptions) clone() AppleCoreAIOptions {
	out := a
	out.ComputeUnit = clonePtr(a.ComputeUnit)
	out.KeepModelCache = clonePtr(a.KeepModelCache)
	out.UseRuntimeOwnedBuffers = clonePtr(a.UseRuntimeOwnedBuffers)
	out.UseBorrowedIO = clonePtr(a.UseBorrowedIO)
	return out
}

// Validate checks AppleCoreAIOptions constraints matching LiteRT 2.5.0's C API.
func (a AppleCoreAIOptions) Validate() error {
	if a.ComputeUnit != nil && (*a.ComputeUnit < AppleCoreAIComputeUnitAuto || *a.ComputeUnit > AppleCoreAIComputeUnitNeuralEngine) {
		return &Error{Op: "AppleCoreAIOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid compute_unit %d", *a.ComputeUnit)}
	}
	return validateTOMLString("AppleCoreAIOptions", "model_cache_directory", a.ModelCacheDir)
}

// ToTOML serializes AppleCoreAIOptions using LiteRT's "apple_coreai" TOML schema.
func (a AppleCoreAIOptions) ToTOML() (string, error) {
	if err := a.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLEnum(&b, "compute_unit", a.ComputeUnit)
	writeTOMLString(&b, "model_cache_directory", a.ModelCacheDir)
	writeTOMLBool(&b, "keep_model_cache", a.KeepModelCache)
	writeTOMLBool(&b, "use_runtime_owned_buffers", a.UseRuntimeOwnedBuffers)
	writeTOMLBool(&b, "use_borrowed_io", a.UseBorrowedIO)
	return b.String(), nil
}

// AddAppleCoreAIOptions attaches validated Apple CoreAI options under
// identifier "apple_coreai".
func (o *Options) AddAppleCoreAIOptions(cfg AppleCoreAIOptions) error {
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
	return o.AddOpaqueOption("apple_coreai", toml)
}
