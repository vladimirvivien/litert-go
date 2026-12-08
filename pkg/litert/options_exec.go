package litert

import (
	"slices"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// RunOption configures Engine.Run and RunnerPool.Run.
type RunOption interface {
	applyRun(*runConfig)
}

// RunnerOption configures Engine.NewRunner.
type RunnerOption interface {
	applyRunner(*runnerConfig)
}

// PoolOption configures Engine.NewRunnerPool.
type PoolOption interface {
	applyPool(*poolConfig)
}

// BufferOption configures Engine.NewInputBuffer and Engine.NewOutputBuffer.
type BufferOption interface {
	applyBuffer(*bufferConfig)
}

type runConfig struct {
	sig         sigSelector
	inputShapes map[string]tensor.Shape
	runOpts     *Options
}

type runnerConfig struct {
	sig         sigSelector
	inputShapes map[string]tensor.Shape
}

type poolConfig struct {
	sig         sigSelector
	inputShapes map[string]tensor.Shape
	compileOpts []CompileOption
}

type bufferConfig struct {
	sig      sigSelector
	shape    tensor.Shape
	hasShape bool
}

// SignatureOption selects a model signature by key or zero-based index across
// Engine.Run, Engine.NewRunner, Engine.NewRunnerPool, RunnerPool.Run,
// Engine.NewInputBuffer, and Engine.NewOutputBuffer.
type SignatureOption struct {
	key     string
	index   int
	byIndex bool
}

// WithSignature selects the named model signature key.
func WithSignature(key string) SignatureOption {
	return SignatureOption{key: key}
}

// WithSignatureIndex selects the zero-based model signature index.
func WithSignatureIndex(index int) SignatureOption {
	return SignatureOption{index: index, byIndex: true}
}

func (o SignatureOption) applySig(sel *sigSelector) {
	if o.byIndex {
		sel.hasIndex = true
		sel.index = o.index
		return
	}
	sel.hasKey = true
	sel.key = o.key
}

func (o SignatureOption) applyRun(c *runConfig)       { o.applySig(&c.sig) }
func (o SignatureOption) applyRunner(c *runnerConfig) { o.applySig(&c.sig) }
func (o SignatureOption) applyPool(c *poolConfig)     { o.applySig(&c.sig) }
func (o SignatureOption) applyBuffer(c *bufferConfig) { o.applySig(&c.sig) }

// InputShapesOption specifies per-input runtime tensor shapes across
// Engine.Run, Engine.NewRunner, Engine.NewRunnerPool, and RunnerPool.Run.
type InputShapesOption struct {
	shapes map[string]tensor.Shape
}

// WithInputShapes sets runtime input tensor shapes keyed by input tensor name.
func WithInputShapes(shapes map[string]tensor.Shape) InputShapesOption {
	return InputShapesOption{shapes: cloneShapesMap(shapes)}
}

// WithInputShape sets a single runtime input tensor shape by name.
func WithInputShape(name string, dims ...int32) InputShapesOption {
	return InputShapesOption{
		shapes: map[string]tensor.Shape{
			name: tensor.Shape(dims).Clone(),
		},
	}
}

func (o InputShapesOption) applyRun(c *runConfig) {
	mergeShapes(&c.inputShapes, o.shapes)
}

func (o InputShapesOption) applyRunner(c *runnerConfig) {
	mergeShapes(&c.inputShapes, o.shapes)
}

func (o InputShapesOption) applyPool(c *poolConfig) {
	mergeShapes(&c.inputShapes, o.shapes)
}

type runOptsOption struct {
	opts *Options
}

// WithRunOptions passes per-invocation *Options to LiteRtRunCompiledModelWithOptions
// on Engine.Run or RunnerPool.Run.
func WithRunOptions(opts *Options) RunOption {
	return runOptsOption{opts: opts}
}

func (o runOptsOption) applyRun(c *runConfig) {
	c.runOpts = o.opts
}

type poolCompileOptions struct {
	opts []CompileOption
}

// WithPoolCompileOptions overrides per-slot compilation options when creating a
// RunnerPool from an Engine (for example CPUOptions{NumThreads: k}).
func WithPoolCompileOptions(opts ...CompileOption) PoolOption {
	return poolCompileOptions{opts: slices.Clone(opts)}
}

func (o poolCompileOptions) applyPool(c *poolConfig) {
	c.compileOpts = append(c.compileOpts, o.opts...)
}

// BufferOption constructors.
type shapeOption struct {
	dims tensor.Shape
}

// WithShape overrides dynamic tensor dimensions when allocating a buffer via
// Engine.NewInputBuffer or Engine.NewOutputBuffer.
func WithShape(dims ...int32) BufferOption {
	return shapeOption{dims: tensor.Shape(dims).Clone()}
}

func (o shapeOption) applyBuffer(c *bufferConfig) {
	c.shape = o.dims.Clone()
	c.hasShape = true
}

func cloneShapesMap(in map[string]tensor.Shape) map[string]tensor.Shape {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]tensor.Shape, len(in))
	for k, v := range in {
		out[k] = v.Clone()
	}
	return out
}

func mergeShapes(dst *map[string]tensor.Shape, src map[string]tensor.Shape) {
	if len(src) == 0 {
		return
	}
	if *dst == nil {
		*dst = make(map[string]tensor.Shape, len(src))
	}
	for k, v := range src {
		(*dst)[k] = v.Clone()
	}
}
