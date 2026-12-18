package litert

import (
	"strings"
	"testing"
)

func TestCompilerOptionsTOML(t *testing.T) {
	opts := CompilerOptions{
		PartitionStrategy:        new(PartitionStrategyAcyclic),
		MaxPartitions:            new(2),
		RejectPartialCompilation: new(true),
		PositionalInputShapes: []PositionalInputShape{
			{Signature: "serving_default", Dims: []int32{1, 224, 224, 3}},
			{Signature: "", Dims: nil},
		},
		TensorInputShapes: []NamedInputShape{
			{Signature: "prefill", Name: "tokens", Dims: []int32{1, -1}},
		},
		SignatureInputShapes: []NamedInputShape{
			{Signature: "", Name: "mask", Dims: []int32{1, 128}},
		},
		ShapeSpecializations: []ShapeSpecialization{
			{SourceSignature: "prefill", NewSignature: "prefill_128", InputName: "tokens", Dims: []int32{1, 128}},
			{SourceSignature: "", NewSignature: "scalar_sig", InputName: "s", Dims: nil},
		},
	}
	got, err := opts.ToTOML()
	if err != nil {
		t.Fatalf("ToTOML: %v", err)
	}
	for _, want := range []string{
		`partition_strategy = 2`,
		`max_partitions = 2`,
		`reject_partial_compilation = true`,
		`positional_input_shapes = ["serving_default@1:224:224:3", "@"]`,
		`tensor_input_shapes = ["prefill@tokens@1:-1"]`,
		`signature_input_shapes = ["@mask@1:128"]`,
		`shape_specializations = ["prefill@prefill_128@tokens@1:128", "@scalar_sig@s@"]`,
	} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in Compiler TOML:\n%s", want, got)
		}
	}

	empty, err := (CompilerOptions{}).ToTOML()
	if err != nil || empty != "" {
		t.Fatalf("empty CompilerOptions.ToTOML() = (%q, %v), want (\"\", nil)", empty, err)
	}
}

func TestCompilerOptionsValidation(t *testing.T) {
	tests := []struct {
		name string
		opts CompilerOptions
	}{
		{"invalid partition strategy low", CompilerOptions{PartitionStrategy: new(PartitionStrategy(-1))}},
		{"invalid partition strategy high", CompilerOptions{PartitionStrategy: new(PartitionStrategy(3))}},
		{"negative max partitions", CompilerOptions{MaxPartitions: new(-1)}},
		{"positional sig with at", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Signature: "a@b", Dims: []int32{1}}}}},
		{"positional sig with quote", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Signature: `a"b`, Dims: []int32{1}}}}},
		{"positional sig with apostrophe", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Signature: "a'b", Dims: []int32{1}}}}},
		{"positional sig with backslash", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Signature: `a\b`, Dims: []int32{1}}}}},
		{"positional sig with newline", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Signature: "a\nb", Dims: []int32{1}}}}},
		{"positional dim zero", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Dims: []int32{1, 0}}}}},
		{"positional dim -2", CompilerOptions{PositionalInputShapes: []PositionalInputShape{{Dims: []int32{-2}}}}},
		{"tensor empty name", CompilerOptions{TensorInputShapes: []NamedInputShape{{Name: "", Dims: []int32{1}}}}},
		{"signature input bad name char", CompilerOptions{SignatureInputShapes: []NamedInputShape{{Name: "a\rb", Dims: []int32{1}}}}},
		{"spec empty new sig", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{NewSignature: "", InputName: "x", Dims: []int32{1}}}}},
		{"spec empty input name", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{NewSignature: "s1", InputName: "", Dims: []int32{1}}}}},
		{"spec src sig with at", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{SourceSignature: "a@b", NewSignature: "s1", InputName: "x", Dims: []int32{1}}}}},
		{"spec new sig with at", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{NewSignature: "s@1", InputName: "x", Dims: []int32{1}}}}},
		{"spec dynamic dim rejected", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{NewSignature: "s1", InputName: "x", Dims: []int32{1, -1}}}}},
		{"spec zero dim rejected", CompilerOptions{ShapeSpecializations: []ShapeSpecialization{{NewSignature: "s1", InputName: "x", Dims: []int32{0}}}}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tc.opts.ToTOML(); err == nil {
				t.Fatalf("expected validation error for %s", tc.name)
			}
		})
	}
}
