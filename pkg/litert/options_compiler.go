package litert

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// PartitionStrategy selects how LiteRT partitions a graph for compiler plugins.
type PartitionStrategy int

const (
	PartitionStrategyDefault         PartitionStrategy = 0
	PartitionStrategyWeaklyConnected PartitionStrategy = 1
	PartitionStrategyAcyclic         PartitionStrategy = 2
)

// PositionalInputShape overrides one positional input tensor shape for a signature.
type PositionalInputShape struct {
	Signature string
	Dims      []int32
}

// NamedInputShape overrides a tensor or signature input shape by name.
type NamedInputShape struct {
	Signature string
	Name      string
	Dims      []int32
}

// ShapeSpecialization instantiates SourceSignature as a new static signature
// NewSignature with InputName fixed to Dims.
type ShapeSpecialization struct {
	SourceSignature string
	NewSignature    string
	InputName       string
	Dims            []int32
}

// CompilerOptions configures LiteRT compiler-plugin options
// ("compiler_options_string").
type CompilerOptions struct {
	PartitionStrategy        *PartitionStrategy
	MaxPartitions            *int
	RejectPartialCompilation *bool
	PositionalInputShapes    []PositionalInputShape
	TensorInputShapes        []NamedInputShape
	SignatureInputShapes     []NamedInputShape
	ShapeSpecializations     []ShapeSpecialization
}

func (c CompilerOptions) clone() CompilerOptions {
	out := c
	if c.PartitionStrategy != nil {
		out.PartitionStrategy = new(*c.PartitionStrategy)
	}
	if c.MaxPartitions != nil {
		out.MaxPartitions = new(*c.MaxPartitions)
	}
	if c.RejectPartialCompilation != nil {
		out.RejectPartialCompilation = new(*c.RejectPartialCompilation)
	}
	if len(c.PositionalInputShapes) > 0 {
		out.PositionalInputShapes = make([]PositionalInputShape, len(c.PositionalInputShapes))
		for i, p := range c.PositionalInputShapes {
			out.PositionalInputShapes[i] = PositionalInputShape{
				Signature: p.Signature,
				Dims:      slices.Clone(p.Dims),
			}
		}
	}
	if len(c.TensorInputShapes) > 0 {
		out.TensorInputShapes = cloneNamedInputShapes(c.TensorInputShapes)
	}
	if len(c.SignatureInputShapes) > 0 {
		out.SignatureInputShapes = cloneNamedInputShapes(c.SignatureInputShapes)
	}
	if len(c.ShapeSpecializations) > 0 {
		out.ShapeSpecializations = make([]ShapeSpecialization, len(c.ShapeSpecializations))
		for i, s := range c.ShapeSpecializations {
			out.ShapeSpecializations[i] = ShapeSpecialization{
				SourceSignature: s.SourceSignature,
				NewSignature:    s.NewSignature,
				InputName:       s.InputName,
				Dims:            slices.Clone(s.Dims),
			}
		}
	}
	return out
}

func cloneNamedInputShapes(in []NamedInputShape) []NamedInputShape {
	out := make([]NamedInputShape, len(in))
	for i, n := range in {
		out[i] = NamedInputShape{
			Signature: n.Signature,
			Name:      n.Name,
			Dims:      slices.Clone(n.Dims),
		}
	}
	return out
}

func validateCompilerToken(field, val string, forbidAt bool) error {
	if strings.ContainsAny(val, "\"'\\\n\r\x00") {
		return &Error{
			Op:       "CompilerOptions",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("%s contains unsupported character (quote, backslash, newline, carriage return, or NUL)", field),
		}
	}
	if forbidAt && strings.ContainsRune(val, '@') {
		return &Error{
			Op:       "CompilerOptions",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("%s cannot contain '@'", field),
		}
	}
	return nil
}

func validateCompilerDims(field string, dims []int32, requirePositive bool) error {
	for _, d := range dims {
		if requirePositive {
			if d <= 0 {
				return &Error{
					Op:       "CompilerOptions",
					Sentinel: ErrInvalidArgument,
					Msg:      fmt.Sprintf("%s dimensions must be positive, got %d", field, d),
				}
			}
			continue
		}
		if d <= 0 && d != -1 {
			return &Error{
				Op:       "CompilerOptions",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("%s dimensions must be positive or -1, got %d", field, d),
			}
		}
	}
	return nil
}

func formatCompilerDims(dims []int32) string {
	if len(dims) == 0 {
		return ""
	}
	var b strings.Builder
	for i, d := range dims {
		if i > 0 {
			b.WriteByte(':')
		}
		b.WriteString(strconv.FormatInt(int64(d), 10))
	}
	return b.String()
}

// Validate checks CompilerOptions constraints matching LiteRT 2.5.0's C API.
func (c CompilerOptions) Validate() error {
	if c.PartitionStrategy != nil && (*c.PartitionStrategy < PartitionStrategyDefault || *c.PartitionStrategy > PartitionStrategyAcyclic) {
		return &Error{Op: "CompilerOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("invalid partition strategy %d", *c.PartitionStrategy)}
	}
	if c.MaxPartitions != nil && *c.MaxPartitions < 0 {
		return &Error{Op: "CompilerOptions", Sentinel: ErrInvalidArgument, Msg: "max_partitions cannot be negative"}
	}
	for _, p := range c.PositionalInputShapes {
		if err := validateCompilerToken("positional_input_shapes signature", p.Signature, true); err != nil {
			return err
		}
		if err := validateCompilerDims("positional_input_shapes", p.Dims, false); err != nil {
			return err
		}
	}
	for _, t := range c.TensorInputShapes {
		if err := validateNamedInputShape("tensor_input_shapes", t); err != nil {
			return err
		}
	}
	for _, s := range c.SignatureInputShapes {
		if err := validateNamedInputShape("signature_input_shapes", s); err != nil {
			return err
		}
	}
	for _, sp := range c.ShapeSpecializations {
		if sp.NewSignature == "" {
			return &Error{Op: "CompilerOptions", Sentinel: ErrInvalidArgument, Msg: "shape_specializations new signature cannot be empty"}
		}
		if sp.InputName == "" {
			return &Error{Op: "CompilerOptions", Sentinel: ErrInvalidArgument, Msg: "shape_specializations input name cannot be empty"}
		}
		if err := validateCompilerToken("shape_specializations source signature", sp.SourceSignature, true); err != nil {
			return err
		}
		if err := validateCompilerToken("shape_specializations new signature", sp.NewSignature, true); err != nil {
			return err
		}
		if err := validateCompilerToken("shape_specializations input name", sp.InputName, false); err != nil {
			return err
		}
		if err := validateCompilerDims("shape_specializations", sp.Dims, true); err != nil {
			return err
		}
	}
	return nil
}

func validateNamedInputShape(field string, n NamedInputShape) error {
	if n.Name == "" {
		return &Error{Op: "CompilerOptions", Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("%s name cannot be empty", field)}
	}
	if err := validateCompilerToken(field+" signature", n.Signature, true); err != nil {
		return err
	}
	if err := validateCompilerToken(field+" name", n.Name, false); err != nil {
		return err
	}
	return validateCompilerDims(field, n.Dims, false)
}

// ToTOML serializes CompilerOptions using LiteRT's "compiler_options_string" schema.
func (c CompilerOptions) ToTOML() (string, error) {
	if err := c.Validate(); err != nil {
		return "", err
	}
	var b strings.Builder
	writeTOMLEnum(&b, "partition_strategy", c.PartitionStrategy)
	writeTOMLInt(&b, "max_partitions", c.MaxPartitions)
	writeTOMLBool(&b, "reject_partial_compilation", c.RejectPartialCompilation)

	if len(c.PositionalInputShapes) > 0 {
		entries := make([]string, len(c.PositionalInputShapes))
		for i, p := range c.PositionalInputShapes {
			entries[i] = p.Signature + "@" + formatCompilerDims(p.Dims)
		}
		writeTOMLStringArray(&b, "positional_input_shapes", entries)
	}
	if len(c.TensorInputShapes) > 0 {
		entries := make([]string, len(c.TensorInputShapes))
		for i, t := range c.TensorInputShapes {
			entries[i] = t.Signature + "@" + t.Name + "@" + formatCompilerDims(t.Dims)
		}
		writeTOMLStringArray(&b, "tensor_input_shapes", entries)
	}
	if len(c.SignatureInputShapes) > 0 {
		entries := make([]string, len(c.SignatureInputShapes))
		for i, s := range c.SignatureInputShapes {
			entries[i] = s.Signature + "@" + s.Name + "@" + formatCompilerDims(s.Dims)
		}
		writeTOMLStringArray(&b, "signature_input_shapes", entries)
	}
	if len(c.ShapeSpecializations) > 0 {
		entries := make([]string, len(c.ShapeSpecializations))
		for i, sp := range c.ShapeSpecializations {
			entries[i] = sp.SourceSignature + "@" + sp.NewSignature + "@" + sp.InputName + "@" + formatCompilerDims(sp.Dims)
		}
		writeTOMLStringArray(&b, "shape_specializations", entries)
	}
	return b.String(), nil
}

// AddCompilerOptions attaches validated compiler options under
// "compiler_options_string".
func (o *Options) AddCompilerOptions(cfg CompilerOptions) error {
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
	return o.AddOpaqueOption("compiler_options_string", toml)
}
