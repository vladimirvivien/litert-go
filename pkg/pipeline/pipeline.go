// Package pipeline provides declarative, metadata-driven inference pipelines
// over pkg/litert Engine, Runner, and RunnerPool executors.
package pipeline

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

// Executor abstracts the runtime execution targets accepted by New:
// *litert.Engine, *litert.Runner, and *litert.RunnerPool.
type Executor interface {
	ParsedMetadata() (*litert.ModelMetadata, error)
}

type sigSelector struct {
	hasKey   bool
	key      string
	hasIndex bool
	index    int
}

type pipelineConfig struct {
	sig         sigSelector
	inputShapes map[string]tensor.Shape
}

// Option configures Pipeline construction in New.
type Option func(*pipelineConfig)

// WithSignature selects a named signature key on the executor.
func WithSignature(key string) Option {
	return func(c *pipelineConfig) {
		c.sig.hasKey = true
		c.sig.key = key
	}
}

// WithSignatureIndex selects a zero-based signature index on the executor.
func WithSignatureIndex(index int) Option {
	return func(c *pipelineConfig) {
		c.sig.hasIndex = true
		c.sig.index = index
	}
}

// WithInputShapes specifies static runtime shapes keyed by input tensor name
// for Engine- and RunnerPool-backed pipelines.
func WithInputShapes(shapes map[string]tensor.Shape) Option {
	return func(c *pipelineConfig) {
		if len(shapes) == 0 {
			return
		}
		if c.inputShapes == nil {
			c.inputShapes = make(map[string]tensor.Shape, len(shapes))
		}
		for k, v := range shapes {
			c.inputShapes[k] = v.Clone()
		}
	}
}

// WithInputShape specifies a static runtime shape for a single named input
// tensor on Engine- and RunnerPool-backed pipelines.
func WithInputShape(name string, dims ...int32) Option {
	return func(c *pipelineConfig) {
		if c.inputShapes == nil {
			c.inputShapes = make(map[string]tensor.Shape, 1)
		}
		c.inputShapes[name] = tensor.Shape(dims).Clone()
	}
}

type tensorSelector struct {
	hasName  bool
	name     string
	hasIndex bool
	index    int
}

// TensorOption selects a specific input or output tensor by name or index.
// It satisfies ImageOption, AudioOption, VectorOption, ScoreOption, and
// EmbeddingOption.
type TensorOption struct {
	sel tensorSelector
}

// TensorName selects a tensor by signature name.
func TensorName(name string) TensorOption {
	return TensorOption{sel: tensorSelector{hasName: true, name: name}}
}

// TensorIndex selects a tensor by zero-based signature index.
func TensorIndex(index int) TensorOption {
	return TensorOption{sel: tensorSelector{hasIndex: true, index: index}}
}

func (o TensorOption) applyImage(c *imageCfg)         { c.tensor = o.sel }
func (o TensorOption) applyAudio(c *audioCfg)         { c.tensor = o.sel }
func (o TensorOption) applyVector(c *vectorCfg)       { c.tensor = o.sel }
func (o TensorOption) applyScore(c *scoreCfg)         { c.tensor = o.sel }
func (o TensorOption) applyEmbedding(c *embeddingCfg) { c.tensor = o.sel }

// LabelsOption configures class labels for Scores and SSD outputs.
type LabelsOption struct {
	labels []string
	file   string
	isFile bool
}

// Labels sets explicit class labels ordered by class index.
func Labels(labels []string) LabelsOption {
	return LabelsOption{labels: slices.Clone(labels)}
}

// LabelsFile reads newline-delimited class labels from path. An empty path is a
// no-op and falls back to explicit Labels or embedded TFLITE_METADATA labels.
func LabelsFile(path string) LabelsOption {
	return LabelsOption{file: path, isFile: true}
}

func (o LabelsOption) applyScore(c *scoreCfg) {
	if o.isFile {
		if o.file != "" {
			c.labelsFile = o.file
		}
		return
	}
	c.labels = slices.Clone(o.labels)
	c.labelsFile = ""
}

func (o LabelsOption) applySSD(c *ssdCfg) {
	if o.isFile {
		if o.file != "" {
			c.labelsFile = o.file
		}
		return
	}
	c.labels = slices.Clone(o.labels)
	c.labelsFile = ""
}

type sigInfo struct {
	key     string
	index   int
	inputs  []litert.TensorSpec
	outputs []litert.TensorSpec
}

func sigInfoFrom(sig *litert.Signature) *sigInfo {
	if sig == nil {
		return nil
	}
	return &sigInfo{
		key:     sig.Key(),
		index:   sig.Index(),
		inputs:  sig.Inputs(),
		outputs: sig.Outputs(),
	}
}

type tensorBuf interface {
	raw() *litert.TensorBuffer
	viewWriteFloat32(func([]float32) error) error
	viewWriteUint8(func([]uint8) error) error
	viewWriteInt8(func([]int8) error) error
	viewReadFloat32(func([]float32) error) error
	viewReadUint8(func([]uint8) error) error
	viewReadInt8(func([]int8) error) error
	writeAny(any) error
}

type litertBuf struct {
	buf *litert.TensorBuffer
}

func (b litertBuf) raw() *litert.TensorBuffer { return b.buf }

func (b litertBuf) viewWriteFloat32(fn func([]float32) error) error {
	return b.buf.ViewWrite(fn)
}

func (b litertBuf) viewWriteUint8(fn func([]uint8) error) error {
	return b.buf.ViewWrite(fn)
}

func (b litertBuf) viewWriteInt8(fn func([]int8) error) error {
	return b.buf.ViewWrite(fn)
}

func (b litertBuf) viewReadFloat32(fn func([]float32) error) error {
	return b.buf.ViewRead(fn)
}

func (b litertBuf) viewReadUint8(fn func([]uint8) error) error {
	return b.buf.ViewRead(fn)
}

func (b litertBuf) viewReadInt8(fn func([]int8) error) error {
	return b.buf.ViewRead(fn)
}

func (b litertBuf) writeAny(v any) error {
	switch s := v.(type) {
	case []float32:
		return b.buf.WriteSlice(s)
	case []float64:
		return b.buf.WriteSlice(s)
	case []tensor.Float16:
		return b.buf.WriteSlice(s)
	case []tensor.BFloat16:
		return b.buf.WriteSlice(s)
	case []int8:
		return b.buf.WriteSlice(s)
	case []uint8:
		return b.buf.WriteSlice(s)
	case []int16:
		return b.buf.WriteSlice(s)
	case []uint16:
		return b.buf.WriteSlice(s)
	case []int32:
		return b.buf.WriteSlice(s)
	case []uint32:
		return b.buf.WriteSlice(s)
	case []int64:
		return b.buf.WriteSlice(s)
	case []uint64:
		return b.buf.WriteSlice(s)
	case []bool:
		return b.buf.WriteSlice(s)
	default:
		return fmt.Errorf("pipeline: unsupported element slice type %T", v)
	}
}

type execCtx struct {
	inBufs   []tensorBuf
	outBufs  []tensorBuf
	inIndex  map[string]int
	outIndex map[string]int
	invoke   func(context.Context) error
}

type runMeta struct {
	hasLetterbox bool
	letterbox    vision.LetterboxInfo
	dstW         int
	dstH         int
	prepared     any
}

type bindContext struct {
	sig       *sigInfo
	meta      *litert.ModelMetadata
	canResize bool
}

type boundInput[In any] struct {
	staticShapes map[string]tensor.Shape
	dynamicInput string
	prepare      func(in In) (shapes map[string]tensor.Shape, prepared any, err error)
	write        func(ec *execCtx, rm *runMeta, in In) error
	desc         string
}

type boundOutput[Out any] struct {
	read func(ec *execCtx, rm *runMeta) (Out, error)
	desc string
}

// InputSpec describes how caller inputs are encoded into model input tensors.
type InputSpec[In any] struct {
	bind func(bindContext) (boundInput[In], error)
}

// OutputSpec describes how model output tensors are decoded into caller results.
type OutputSpec[Out any] struct {
	bind func(bindContext) (boundOutput[Out], error)
}

type resolvedExecutor struct {
	sig       *sigInfo
	canResize bool
	run       func(ctx context.Context, shapes map[string]tensor.Shape, fn func(*execCtx) error) error
}

type internalExecutor interface {
	Executor
	resolveInternal(sel sigSelector) (*resolvedExecutor, error)
}

// Pipeline binds an Executor to typed input/output stages for imperative execution.
// Pipeline borrows exec and has no separate Close lifecycle.
type Pipeline[In, Out any] struct {
	exec         *resolvedExecutor
	inIndex      map[string]int
	outIndex     map[string]int
	staticShapes map[string]tensor.Shape
	prepare      func(In) (map[string]tensor.Shape, any, error)
	write        func(*execCtx, *runMeta, In) error
	read         func(*execCtx, *runMeta) (Out, error)
	desc         string
}

// New resolves signature specs and model metadata from exec, binds in and out,
// and returns a reusable, concurrency-safe (when backed by a RunnerPool) Pipeline.
func New[In, Out any](exec Executor, in InputSpec[In], out OutputSpec[Out], opts ...Option) (*Pipeline[In, Out], error) {
	if exec == nil {
		return nil, fmt.Errorf("pipeline: %w: nil executor", litert.ErrInvalidArgument)
	}
	if in.bind == nil {
		return nil, fmt.Errorf("pipeline: %w: uninitialized InputSpec", litert.ErrInvalidArgument)
	}
	if out.bind == nil {
		return nil, fmt.Errorf("pipeline: %w: uninitialized OutputSpec", litert.ErrInvalidArgument)
	}

	var cfg pipelineConfig
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	if cfg.sig.hasKey && cfg.sig.hasIndex {
		return nil, fmt.Errorf("pipeline: %w: cannot combine WithSignature and WithSignatureIndex", litert.ErrInvalidArgument)
	}
	if cfg.sig.hasIndex && cfg.sig.index < 0 {
		return nil, fmt.Errorf("pipeline: %w: negative signature index %d", litert.ErrInvalidArgument, cfg.sig.index)
	}

	resolved, err := resolveExecutor(exec, cfg.sig)
	if err != nil {
		return nil, err
	}

	effectiveSig := cloneSigInfo(resolved.sig)
	var staticShapes map[string]tensor.Shape
	if len(cfg.inputShapes) > 0 {
		staticShapes = make(map[string]tensor.Shape, len(cfg.inputShapes))
		for name, dims := range cfg.inputShapes {
			idx := findInputIndex(effectiveSig.inputs, name)
			if idx < 0 {
				return nil, fmt.Errorf("pipeline: %w: unknown input tensor %q in WithInputShapes", litert.ErrInvalidArgument, name)
			}
			if dims.IsDynamic() {
				return nil, fmt.Errorf("pipeline: %w: WithInputShapes[%q] contains dynamic dimension %s", litert.ErrInvalidArgument, name, dims.String())
			}
			if !resolved.canResize {
				if !effectiveSig.inputs[idx].Type.Shape.Equal(dims) {
					return nil, fmt.Errorf("pipeline: %w: cannot resize fixed *litert.Runner input %q from %s to %s; pass WithInputShapes to Engine.NewRunner or use *litert.Engine or *litert.RunnerPool",
						litert.ErrInvalidArgument, name, effectiveSig.inputs[idx].Type.Shape.String(), dims.String())
				}
				continue
			}
			effectiveSig.inputs[idx].Type.Shape = dims.Clone()
			effectiveSig.inputs[idx].Type.Unranked = false
			staticShapes[name] = dims.Clone()
		}
	}

	meta, metaErr := exec.ParsedMetadata()
	if metaErr != nil {
		if errors.Is(metaErr, litert.ErrNotFound) || errors.Is(metaErr, litert.ErrUnsupported) {
			meta = nil
		} else {
			return nil, metaErr
		}
	}
	// TFLITE_METADATA only describes subgraph 0; avoid misapplying it to other signatures.
	if effectiveSig.index != 0 {
		meta = nil
	}

	bc := bindContext{sig: effectiveSig, meta: meta, canResize: resolved.canResize}
	bIn, err := in.bind(bc)
	if err != nil {
		return nil, err
	}
	if len(bIn.staticShapes) > 0 {
		if !resolved.canResize {
			return nil, fmt.Errorf("pipeline: %w: executor cannot resize dynamic inputs; pass WithInputShapes to Engine.NewRunner or use *litert.Engine or *litert.RunnerPool", litert.ErrInvalidArgument)
		}
		if staticShapes == nil {
			staticShapes = make(map[string]tensor.Shape, len(bIn.staticShapes))
		}
		for name, dims := range bIn.staticShapes {
			staticShapes[name] = dims.Clone()
			if idx := findInputIndex(effectiveSig.inputs, name); idx >= 0 {
				effectiveSig.inputs[idx].Type.Shape = dims.Clone()
				effectiveSig.inputs[idx].Type.Unranked = false
			}
		}
	}

	for _, sp := range effectiveSig.inputs {
		if sp.Name == bIn.dynamicInput && bIn.prepare != nil {
			continue
		}
		if sp.Type.IsDynamic() {
			return nil, fmt.Errorf("pipeline: %w: dynamic input %q (%s) requires WithInputShape or WithInputShapes",
				litert.ErrInvalidArgument, sp.Name, sp.Type.Shape.String())
		}
	}

	bOut, err := out.bind(bc)
	if err != nil {
		return nil, err
	}

	inIndex := makeTensorIndex(effectiveSig.inputs)
	outIndex := makeTensorIndex(effectiveSig.outputs)

	var desc strings.Builder
	fmt.Fprintf(&desc, "signature=%s", effectiveSig.key)
	if bIn.desc != "" {
		desc.WriteString(" | in: ")
		desc.WriteString(bIn.desc)
	}
	if bOut.desc != "" {
		desc.WriteString(" | out: ")
		desc.WriteString(bOut.desc)
	}

	if len(staticShapes) == 0 {
		staticShapes = nil
	}

	return &Pipeline[In, Out]{
		exec:         resolved,
		inIndex:      inIndex,
		outIndex:     outIndex,
		staticShapes: staticShapes,
		prepare:      bIn.prepare,
		write:        bIn.write,
		read:         bOut.read,
		desc:         desc.String(),
	}, nil
}

// Run executes the bound inference pipeline for input and returns the decoded output.
func (p *Pipeline[In, Out]) Run(ctx context.Context, input In) (Out, error) {
	var zero Out
	if p == nil || p.exec == nil || p.write == nil || p.read == nil {
		return zero, fmt.Errorf("pipeline: %w: nil pipeline", litert.ErrInvalidArgument)
	}
	if ctx != nil {
		if cErr := ctx.Err(); cErr != nil {
			return zero, cErr
		}
	}

	shapes := p.staticShapes
	var prepared any
	if p.prepare != nil {
		runShapes, prep, pErr := p.prepare(input)
		if pErr != nil {
			return zero, pErr
		}
		prepared = prep
		switch {
		case len(runShapes) == 0:
		case len(p.staticShapes) == 0:
			shapes = runShapes
		default:
			merged := make(map[string]tensor.Shape, len(p.staticShapes)+len(runShapes))
			maps.Copy(merged, p.staticShapes)
			maps.Copy(merged, runShapes)
			shapes = merged
		}
	}

	var out Out
	if err := p.exec.run(ctx, shapes, func(ec *execCtx) error {
		ec.inIndex = p.inIndex
		ec.outIndex = p.outIndex
		rm := runMeta{prepared: prepared}
		if wErr := p.write(ec, &rm, input); wErr != nil {
			return wErr
		}
		if rErr := ec.invoke(ctx); rErr != nil {
			return rErr
		}
		res, rdErr := p.read(ec, &rm)
		if rdErr != nil {
			return rdErr
		}
		out = res
		return nil
	}); err != nil {
		return zero, err
	}
	return out, nil
}

// Describe returns a human-readable summary of the resolved signature, tensor
// bindings, and configuration sources.
func (p *Pipeline[In, Out]) Describe() string {
	if p == nil {
		return ""
	}
	return p.desc
}

func resolveExecutor(exec Executor, sel sigSelector) (*resolvedExecutor, error) {
	switch v := exec.(type) {
	case *litert.Engine:
		if v == nil || v.Model() == nil {
			return nil, litert.ErrClosed
		}
		sig, baseOpts, err := resolveEngineSignature(v, sel)
		if err != nil {
			return nil, err
		}
		return &resolvedExecutor{
			sig:       sigInfoFrom(sig),
			canResize: true,
			run: func(ctx context.Context, shapes map[string]tensor.Shape, fn func(*execCtx) error) error {
				opts := baseOpts
				if len(shapes) > 0 {
					opts = make([]litert.RunnerOption, len(baseOpts), len(baseOpts)+1)
					copy(opts, baseOpts)
					opts = append(opts, litert.WithInputShapes(shapes))
				}
				return v.Do(ctx, func(r *litert.Runner) error {
					return fn(runnerExecCtx(r))
				}, opts...)
			},
		}, nil

	case *litert.Runner:
		if v == nil {
			return nil, litert.ErrClosed
		}
		sig := v.Signature()
		if sig == nil {
			return nil, litert.ErrClosed
		}
		if err := validateStaticSig(sig, sel); err != nil {
			return nil, err
		}
		sInfo := sigInfoFrom(sig)
		if v.NumInputs() != len(sInfo.inputs) || v.NumOutputs() != len(sInfo.outputs) {
			return nil, fmt.Errorf("pipeline: %w: runner buffer counts (%d in, %d out) do not match signature %q (%d in, %d out)",
				litert.ErrInvalidArgument, v.NumInputs(), v.NumOutputs(), sInfo.key, len(sInfo.inputs), len(sInfo.outputs))
		}
		baseEC := runnerExecCtx(v)
		return &resolvedExecutor{
			sig:       sInfo,
			canResize: false,
			run: func(_ context.Context, _ map[string]tensor.Shape, fn func(*execCtx) error) error {
				ec := *baseEC
				return fn(&ec)
			},
		}, nil

	case *litert.RunnerPool:
		if v == nil {
			return nil, litert.ErrClosed
		}
		sig := v.Signature()
		if sig == nil {
			return nil, litert.ErrClosed
		}
		if err := validateStaticSig(sig, sel); err != nil {
			return nil, err
		}
		return &resolvedExecutor{
			sig:       sigInfoFrom(sig),
			canResize: true,
			run: func(ctx context.Context, shapes map[string]tensor.Shape, fn func(*execCtx) error) error {
				if len(shapes) == 0 {
					return v.Do(ctx, func(r *litert.Runner) error {
						return fn(runnerExecCtx(r))
					})
				}
				return v.Do(ctx, func(r *litert.Runner) error {
					return fn(runnerExecCtx(r))
				}, litert.WithInputShapes(shapes))
			},
		}, nil

	case internalExecutor:
		return v.resolveInternal(sel)

	default:
		return nil, fmt.Errorf("pipeline: %w: unsupported Executor %T (expected *litert.Engine, *litert.Runner, or *litert.RunnerPool)", litert.ErrInvalidArgument, exec)
	}
}

func cloneSigInfo(s *sigInfo) *sigInfo {
	if s == nil {
		return nil
	}
	cloneSpecs := func(in []litert.TensorSpec) []litert.TensorSpec {
		out := make([]litert.TensorSpec, len(in))
		for i, sp := range in {
			sp.Type.Shape = sp.Type.Shape.Clone()
			sp.Type.Strides = slices.Clone(sp.Type.Strides)
			sp.Quantization.Scales = slices.Clone(sp.Quantization.Scales)
			sp.Quantization.ZeroPoints = slices.Clone(sp.Quantization.ZeroPoints)
			out[i] = sp
		}
		return out
	}
	return &sigInfo{
		key:     s.key,
		index:   s.index,
		inputs:  cloneSpecs(s.inputs),
		outputs: cloneSpecs(s.outputs),
	}
}

func findInputIndex(specs []litert.TensorSpec, name string) int {
	for i, sp := range specs {
		if sp.Name == name {
			return i
		}
	}
	return -1
}

func resolveEngineSignature(eng *litert.Engine, sel sigSelector) (*litert.Signature, []litert.RunnerOption, error) {
	switch {
	case sel.hasKey:
		sig, err := eng.Signature(sel.key)
		if err != nil {
			return nil, nil, err
		}
		return sig, []litert.RunnerOption{litert.WithSignature(sel.key)}, nil

	case sel.hasIndex:
		sigs := eng.Signatures()
		var sig *litert.Signature
		if len(sigs) == 0 && sel.index == 0 {
			sig = eng.DefaultSignature()
		} else if sel.index >= 0 && sel.index < len(sigs) {
			sig = sigs[sel.index]
		}
		if sig == nil {
			return nil, nil, fmt.Errorf("pipeline: %w: signature index %d out of range", litert.ErrNotFound, sel.index)
		}
		return sig, []litert.RunnerOption{litert.WithSignatureIndex(sel.index)}, nil

	default:
		sig := eng.DefaultSignature()
		if sig == nil {
			return nil, nil, fmt.Errorf("pipeline: %w: model has no default signature", litert.ErrNotFound)
		}
		return sig, nil, nil
	}
}

func validateStaticSig(sig *litert.Signature, sel sigSelector) error {
	if sel.hasKey && sig.Key() != sel.key {
		return fmt.Errorf("pipeline: %w: executor is bound to signature %q, cannot select %q", litert.ErrInvalidArgument, sig.Key(), sel.key)
	}
	if sel.hasIndex && sig.Index() != sel.index {
		return fmt.Errorf("pipeline: %w: executor is bound to signature index %d, cannot select %d", litert.ErrInvalidArgument, sig.Index(), sel.index)
	}
	return nil
}

func runnerExecCtx(r *litert.Runner) *execCtx {
	nIn := r.NumInputs()
	nOut := r.NumOutputs()
	inBufs := make([]tensorBuf, nIn)
	for i := range nIn {
		inBufs[i] = litertBuf{buf: r.Input(i)}
	}
	outBufs := make([]tensorBuf, nOut)
	for i := range nOut {
		outBufs[i] = litertBuf{buf: r.Output(i)}
	}
	return &execCtx{
		inBufs:  inBufs,
		outBufs: outBufs,
		invoke: func(runCtx context.Context) error {
			return r.Run(runCtx)
		},
	}
}

func makeTensorIndex(specs []litert.TensorSpec) map[string]int {
	if len(specs) == 0 {
		return nil
	}
	m := make(map[string]int, len(specs))
	for i, sp := range specs {
		if sp.Name != "" {
			m[sp.Name] = i
		}
	}
	return m
}

func resolveTensorSpec(specs []litert.TensorSpec, sel tensorSelector, kind string) (litert.TensorSpec, int, error) {
	if len(specs) == 0 {
		return litert.TensorSpec{}, -1, fmt.Errorf("pipeline: %w: signature has no %s tensors", litert.ErrInvalidArgument, kind)
	}
	switch {
	case sel.hasName:
		if sel.name == "" {
			return litert.TensorSpec{}, -1, fmt.Errorf("pipeline: %w: empty %s tensor name", litert.ErrInvalidArgument, kind)
		}
		for i, sp := range specs {
			if sp.Name == sel.name {
				return sp, i, nil
			}
		}
		return litert.TensorSpec{}, -1, fmt.Errorf("pipeline: %w: %s tensor %q not found", litert.ErrNotFound, kind, sel.name)

	case sel.hasIndex:
		if sel.index < 0 || sel.index >= len(specs) {
			return litert.TensorSpec{}, -1, fmt.Errorf("pipeline: %w: %s tensor index %d out of range [0, %d)", litert.ErrInvalidArgument, kind, sel.index, len(specs))
		}
		return specs[sel.index], sel.index, nil

	default:
		return specs[0], 0, nil
	}
}

func resolveLabels(explicit []string, filePath string, meta *litert.ModelMetadata, outIdx int) ([]string, string, error) {
	if filePath != "" {
		raw, err := os.ReadFile(filePath)
		if err != nil {
			return nil, "", fmt.Errorf("pipeline: read labels file %q: %w", filePath, err)
		}
		return splitTrimmedLabels(raw), "file:" + filepath.Base(filePath), nil
	}
	if len(explicit) > 0 {
		return slices.Clone(explicit), fmt.Sprintf("explicit(%d)", len(explicit)), nil
	}
	if meta != nil {
		if ls, ok := meta.OutputLabels(outIdx); ok && len(ls) > 0 {
			return ls, fmt.Sprintf("metadata(%d)", len(ls)), nil
		}
		if ls, ok := meta.Labels(); ok && len(ls) > 0 {
			return ls, fmt.Sprintf("metadata(%d)", len(ls)), nil
		}
	}
	return nil, "none", nil
}

func splitTrimmedLabels(raw []byte) []string {
	s := strings.ReplaceAll(string(raw), "\r\n", "\n")
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return nil
	}
	lines := strings.Split(s, "\n")
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	return lines
}

func readFloat32OrDequant(buf tensorBuf, dtype litert.ElementType, q tensor.QuantParams) ([]float32, error) {
	var out []float32
	switch dtype {
	case litert.ElementFloat32:
		if err := buf.viewReadFloat32(func(src []float32) error {
			out = slices.Clone(src)
			return nil
		}); err != nil {
			return nil, err
		}
		return out, nil

	case litert.ElementUInt8:
		if err := buf.viewReadUint8(func(src []uint8) error {
			out = make([]float32, len(src))
			if q.Scale > 0 {
				return tensor.DequantizeUint8Into(out, src, q)
			}
			for i, b := range src {
				out[i] = float32(b) / 255.0
			}
			return nil
		}); err != nil {
			return nil, err
		}
		return out, nil

	case litert.ElementInt8:
		if err := buf.viewReadInt8(func(src []int8) error {
			out = make([]float32, len(src))
			if q.Scale > 0 {
				return tensor.DequantizeInt8Into(out, src, q)
			}
			for i, v := range src {
				out[i] = float32(v)
			}
			return nil
		}); err != nil {
			return nil, err
		}
		return out, nil

	default:
		return nil, fmt.Errorf("pipeline: unsupported tensor element type %s", dtype)
	}
}
