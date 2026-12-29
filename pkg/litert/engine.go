package litert

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type externalBinding struct {
	signatureName string
	tensorName    string
	data          []byte
}

type customOpSpec struct {
	name    string
	version int
	kernel  CustomOpKernel
}

type openConfig struct {
	libDir               string
	accel                Accelerator
	hasCPU               bool
	cpuOpts              CPUOptions
	hasGPU               bool
	gpuOpts              GPUOptions
	hasRuntime           bool
	runtimeOpts          RuntimeOptions
	hasCompiler          bool
	compilerOpts         CompilerOptions
	hasAppleCoreAI       bool
	appleCoreAIOpts      AppleCoreAIOptions
	hasIntelOpenVINO     bool
	intelOpenVINOOpts    IntelOpenVINOOptions
	hasQualcomm          bool
	qualcommOpts         QualcommOptions
	hasMediaTek          bool
	mediaTekOpts         MediaTekOptions
	hasGoogleTensor      bool
	googleTensorOpts     GoogleTensorOptions
	envOpts              []EnvOption
	hasLogSeverity       bool
	logSeverity          LogSeverity
	cacheDir             string
	dispatchLibDir       string
	compilerPluginLibDir string
	externalBindings     []externalBinding
	customOps            []customOpSpec
}

func (c openConfig) clone() openConfig {
	c.envOpts = slices.Clone(c.envOpts)
	c.externalBindings = slices.Clone(c.externalBindings)
	c.customOps = slices.Clone(c.customOps)
	c.gpuOpts.ExternalTensorPatterns = slices.Clone(c.gpuOpts.ExternalTensorPatterns)
	c.gpuOpts.BufferStorageTensorPatterns = slices.Clone(c.gpuOpts.BufferStorageTensorPatterns)
	c.runtimeOpts.SelectedSignatures = slices.Clone(c.runtimeOpts.SelectedSignatures)
	c.compilerOpts = c.compilerOpts.clone()
	c.appleCoreAIOpts = c.appleCoreAIOpts.clone()
	c.intelOpenVINOOpts = c.intelOpenVINOOpts.clone()
	c.qualcommOpts = c.qualcommOpts.clone()
	c.mediaTekOpts = c.mediaTekOpts.clone()
	c.googleTensorOpts = c.googleTensorOpts.clone()
	return c
}

// OpenOption configures Open and OpenBytes (and OpenFD on Unix).
type OpenOption interface {
	applyOpen(*openConfig)
}

// CompileOption configures model compilation for Open, OpenBytes (OpenFD on
// Unix), and WithPoolCompileOptions on Engine.NewRunnerPool.
type CompileOption interface {
	OpenOption
	applyCompile(*openConfig)
}

type openOptionFunc func(*openConfig)

func (f openOptionFunc) applyOpen(c *openConfig) { f(c) }

type compileOptionFunc func(*openConfig)

func (f compileOptionFunc) applyOpen(c *openConfig)    { f(c) }
func (f compileOptionFunc) applyCompile(c *openConfig) { f(c) }

// WithLibDir sets the directory searched for libLiteRt before LITERT_LIB.
func WithLibDir(dir string) OpenOption {
	return openOptionFunc(func(c *openConfig) { c.libDir = dir })
}

// WithAccelerator sets the hardware accelerator selection bitmask (defaults to AccelCPU).
func WithAccelerator(accel Accelerator) CompileOption {
	return compileOptionFunc(func(c *openConfig) { c.accel = accel })
}

// WithCPUOptions configures the CPU/XNNPACK accelerator delegate options.
func WithCPUOptions(cfg CPUOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasCPU = true
		c.cpuOpts = cfg
	})
}

// WithGPUOptions configures GPU accelerator delegate options.
func WithGPUOptions(cfg GPUOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasGPU = true
		c.gpuOpts = cfg
	})
}

// WithRuntimeOptions configures general runtime options.
func WithRuntimeOptions(cfg RuntimeOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasRuntime = true
		c.runtimeOpts = cfg
	})
}

// WithCompilerOptions configures compiler-plugin partitioning and shape options.
func WithCompilerOptions(cfg CompilerOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasCompiler = true
		c.compilerOpts = cfg.clone()
	})
}

// WithAppleCoreAIOptions configures Apple CoreAI vendor plugin options.
func WithAppleCoreAIOptions(cfg AppleCoreAIOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasAppleCoreAI = true
		c.appleCoreAIOpts = cfg.clone()
	})
}

// WithIntelOpenVINOOptions configures Intel OpenVINO vendor plugin options.
func WithIntelOpenVINOOptions(cfg IntelOpenVINOOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasIntelOpenVINO = true
		c.intelOpenVINOOpts = cfg.clone()
	})
}

// WithQualcommOptions configures Qualcomm vendor plugin options.
func WithQualcommOptions(cfg QualcommOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasQualcomm = true
		c.qualcommOpts = cfg.clone()
	})
}

// WithMediaTekOptions configures MediaTek vendor plugin options.
func WithMediaTekOptions(cfg MediaTekOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasMediaTek = true
		c.mediaTekOpts = cfg.clone()
	})
}

// WithGoogleTensorOptions configures Google Tensor vendor plugin options.
func WithGoogleTensorOptions(cfg GoogleTensorOptions) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.hasGoogleTensor = true
		c.googleTensorOpts = cfg.clone()
	})
}

// WithEnvOptions appends raw Environment configuration options.
func WithEnvOptions(opts ...EnvOption) OpenOption {
	return openOptionFunc(func(c *openConfig) { c.envOpts = append(c.envOpts, opts...) })
}

// WithLogSeverity sets the minimum LiteRT runtime logging threshold.
func WithLogSeverity(sev LogSeverity) OpenOption {
	return openOptionFunc(func(c *openConfig) {
		c.hasLogSeverity = true
		c.logSeverity = sev
	})
}

// WithCacheDir configures the LiteRT compiler cache directory.
func WithCacheDir(dir string) OpenOption {
	return openOptionFunc(func(c *openConfig) { c.cacheDir = dir })
}

// WithDispatchLibraryDir sets EnvDispatchLibraryDir for vendor NPU dispatch
// library discovery.
func WithDispatchLibraryDir(dir string) OpenOption {
	return openOptionFunc(func(c *openConfig) { c.dispatchLibDir = dir })
}

// WithCompilerPluginLibraryDir sets EnvCompilerPluginLibraryDir for vendor NPU
// compiler plugin discovery.
func WithCompilerPluginLibraryDir(dir string) OpenOption {
	return openOptionFunc(func(c *openConfig) { c.compilerPluginLibDir = dir })
}

// WithExternalTensorBinding binds caller-owned host memory data to tensorName
// inside signatureName during model compilation. The caller must keep data
// immutable for the lifetime of the resulting Engine (and any RunnerPools).
func WithExternalTensorBinding(signatureName, tensorName string, data []byte) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.externalBindings = append(c.externalBindings, externalBinding{
			signatureName: signatureName,
			tensorName:    tensorName,
			data:          data,
		})
	})
}

// WithCustomOpKernel registers a Go-backed custom operator kernel for name and
// version during model compilation (including Open, OpenBytes, OpenFD, and
// Engine.NewRunnerPool).
func WithCustomOpKernel(name string, version int, kernel CustomOpKernel) CompileOption {
	return compileOptionFunc(func(c *openConfig) {
		c.customOps = append(c.customOps, customOpSpec{
			name:    name,
			version: version,
			kernel:  kernel,
		})
	})
}

type sigSelector struct {
	hasKey   bool
	key      string
	hasIndex bool
	index    int
}

// Engine manages a loaded LiteRT Environment, Model, CompiledModel, and active
// signature shape state.
type Engine struct {
	env           *Environment
	model         *Model
	cm            *CompiledModel
	compileCfg    openConfig
	state         shapeState
	poolsMu       sync.Mutex
	pools         map[*RunnerPool]struct{}
	inflightPools sync.WaitGroup
	closed        atomic.Bool
}

// Open loads a .tflite file from modelPath, compiles it with opts, and returns
// an owning Engine ready for one-shot Run or reusable NewRunner execution.
func Open(ctx context.Context, modelPath string, opts ...OpenOption) (*Engine, error) {
	return openEngine(ctx, func(env *Environment) (*Model, error) {
		return OpenModelFromFile(env, modelPath)
	}, opts...)
}

// OpenBytes loads an in-memory .tflite model buffer, compiles it with opts,
// and returns an owning Engine. Callers must not mutate data while the Engine
// remains open.
func OpenBytes(ctx context.Context, data []byte, opts ...OpenOption) (*Engine, error) {
	return openEngine(ctx, func(env *Environment) (*Model, error) {
		return OpenModelFromBuffer(env, data)
	}, opts...)
}

func openEngine(ctx context.Context, loadModel func(*Environment) (*Model, error), opts ...OpenOption) (*Engine, error) {
	if ctx != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
	}

	cfg := openConfig{accel: AccelCPU}
	for _, o := range opts {
		if o != nil {
			o.applyOpen(&cfg)
		}
	}

	syms, err := ensureInit(cfg.libDir)
	if err != nil {
		return nil, err
	}

	envOpts := buildEnvOptions(&cfg)
	env, err := newEnvironmentWithSymbols(syms, envOpts...)
	if err != nil {
		return nil, err
	}

	model, err := loadModel(env)
	if err != nil {
		_ = env.Close()
		return nil, err
	}

	cm, usedCPUFallback, compileErr := compileWithFallback(syms, env, model, &cfg)
	if compileErr != nil {
		_ = model.Close()
		_ = env.Close()
		return nil, compileErr
	}
	storedCfg := cfg.clone()
	if usedCPUFallback {
		storedCfg.accel &^= AccelGPU
		storedCfg.hasGPU = false
	}

	return &Engine{
		env:        env,
		model:      model,
		cm:         cm,
		compileCfg: storedCfg,
		state: shapeState{
			cm:             cm,
			activeShapes:   make(map[int][]tensor.Shape),
			activeOutTypes: make(map[int][]TensorType),
		},
		pools: make(map[*RunnerPool]struct{}),
	}, nil
}

func shouldFallbackToCPU(accel Accelerator, err error) bool {
	if accel&AccelGPU == 0 || accel&AccelCPU == 0 {
		return false
	}
	return errors.Is(err, ErrRuntimeFailure) || errors.Is(err, ErrUnsupported) || errors.Is(err, ErrCompilation)
}

func compileWithFallback(syms *capi.Symbols, env *Environment, model *Model, cfg *openConfig) (*CompiledModel, bool, error) {
	compileOpts, err := buildCompileOptions(syms, cfg)
	if err != nil {
		return nil, false, err
	}
	cm, compileErr := Compile(env, model, compileOpts)
	_ = compileOpts.Close()
	if compileErr == nil || !shouldFallbackToCPU(cfg.accel, compileErr) {
		return cm, false, compileErr
	}

	fbCfg := cfg.clone()
	fbCfg.accel &^= AccelGPU
	fbCfg.hasGPU = false
	fbOpts, bErr := buildCompileOptions(syms, &fbCfg)
	if bErr != nil {
		return nil, false, compileErr
	}
	fbCM, fbErr := Compile(env, model, fbOpts)
	_ = fbOpts.Close()
	if fbErr != nil {
		return nil, false, compileErr
	}
	return fbCM, true, nil
}

func buildEnvOptions(cfg *openConfig) []EnvOption {
	var all []EnvOption
	all = append(all, cfg.envOpts...)
	if cfg.hasLogSeverity {
		all = append(all, EnvIntOption(EnvMinLoggerSeverity, int64(cfg.logSeverity)))
	}
	if cfg.cacheDir != "" {
		all = append(all, EnvStringOption(EnvCompilerCacheDir, cfg.cacheDir))
	}
	if cfg.dispatchLibDir != "" {
		all = append(all, EnvStringOption(EnvDispatchLibraryDir, cfg.dispatchLibDir))
	}
	if cfg.compilerPluginLibDir != "" {
		all = append(all, EnvStringOption(EnvCompilerPluginLibraryDir, cfg.compilerPluginLibDir))
	}
	return all
}

func buildCompileOptions(syms *capi.Symbols, cfg *openConfig) (*Options, error) {
	o, err := newOptionsWithSymbols(syms, cfg.accel)
	if err != nil {
		return nil, err
	}
	if cfg.hasCPU {
		if addErr := o.AddCPUOptions(cfg.cpuOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasGPU {
		if addErr := o.AddGPUOptions(cfg.gpuOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasRuntime {
		if addErr := o.AddRuntimeOptions(cfg.runtimeOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasCompiler {
		if addErr := o.AddCompilerOptions(cfg.compilerOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasAppleCoreAI {
		if addErr := o.AddAppleCoreAIOptions(cfg.appleCoreAIOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasIntelOpenVINO {
		if addErr := o.AddIntelOpenVINOOptions(cfg.intelOpenVINOOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasQualcomm {
		if addErr := o.AddQualcommOptions(cfg.qualcommOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasMediaTek {
		if addErr := o.AddMediaTekOptions(cfg.mediaTekOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	if cfg.hasGoogleTensor {
		if addErr := o.AddGoogleTensorOptions(cfg.googleTensorOpts); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	for _, eb := range cfg.externalBindings {
		if addErr := o.AddExternalTensorBinding(eb.signatureName, eb.tensorName, eb.data); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	for _, op := range cfg.customOps {
		if addErr := o.AddCustomOpKernel(op.name, op.version, op.kernel); addErr != nil {
			_ = o.Close()
			return nil, addErr
		}
	}
	return o, nil
}

func (e *Engine) valid() bool {
	return e != nil && !e.closed.Load() && e.cm.valid() && e.model.valid() && e.env.valid()
}

func (e *Engine) beginPoolCreate() bool {
	if e == nil {
		return false
	}
	e.poolsMu.Lock()
	defer e.poolsMu.Unlock()
	if e.closed.Load() || !e.cm.valid() || !e.model.valid() || !e.env.valid() {
		return false
	}
	e.inflightPools.Add(1)
	return true
}

func (e *Engine) endPoolCreate() {
	e.inflightPools.Done()
}

func (e *Engine) registerPool(p *RunnerPool) bool {
	e.poolsMu.Lock()
	defer e.poolsMu.Unlock()
	if e.closed.Load() {
		return false
	}
	if e.pools == nil {
		e.pools = make(map[*RunnerPool]struct{})
	}
	e.pools[p] = struct{}{}
	return true
}

func (e *Engine) unregisterPool(p *RunnerPool) {
	if e == nil || p == nil {
		return
	}
	e.poolsMu.Lock()
	delete(e.pools, p)
	e.poolsMu.Unlock()
}

// Close destroys any active RunnerPools derived from e first, then destroys e's
// owned runtime resources in LIFO order.
func (e *Engine) Close() error {
	if e == nil {
		return nil
	}
	e.poolsMu.Lock()
	if e.closed.Swap(true) {
		e.poolsMu.Unlock()
		return nil
	}
	e.poolsMu.Unlock()

	e.inflightPools.Wait()

	e.poolsMu.Lock()
	var pools []*RunnerPool
	if len(e.pools) > 0 {
		pools = make([]*RunnerPool, 0, len(e.pools))
		for p := range e.pools {
			pools = append(pools, p)
		}
		clear(e.pools)
	}
	e.poolsMu.Unlock()

	errs := make([]error, 0, len(pools)+3)
	for _, p := range pools {
		errs = append(errs, p.Close())
	}
	errs = append(errs, e.cm.Close(), e.model.Close(), e.env.Close())
	return errors.Join(errs...)
}

// DefaultSignature returns the model's primary signature or main subgraph metadata.
func (e *Engine) DefaultSignature() *Signature {
	if !e.valid() {
		return nil
	}
	return e.cm.DefaultSignature()
}

// Signatures returns the list of signatures exposed by the model.
func (e *Engine) Signatures() []*Signature {
	if !e.valid() {
		return nil
	}
	return e.cm.Signatures()
}

// Signature looks up a signature by key.
func (e *Engine) Signature(key string) (*Signature, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.cm.Signature(key)
}

// Metadata reads an embedded model metadata entry by key.
func (e *Engine) Metadata(key string) ([]byte, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.model.Metadata(key)
}

// Model returns the underlying loaded Model, or nil if closed.
func (e *Engine) Model() *Model {
	if !e.valid() {
		return nil
	}
	return e.model
}

// CompiledModel returns the underlying CompiledModel, or nil if closed.
func (e *Engine) CompiledModel() *CompiledModel {
	if !e.valid() {
		return nil
	}
	return e.cm
}

// Environment returns the underlying Environment, or nil if closed.
func (e *Engine) Environment() *Environment {
	if !e.valid() {
		return nil
	}
	return e.env
}

// Accelerators reports the hardware accelerators registered in e's Environment.
func (e *Engine) Accelerators() ([]AcceleratorInfo, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.env.Accelerators()
}

// SetDispatchAnnotation sets an NPU/delegate dispatch annotation on the
// selected signature (defaulting to the primary signature).
func (e *Engine) SetDispatchAnnotation(key, value string, opts ...SignatureOption) error {
	if !e.valid() {
		return ErrClosed
	}
	var sel sigSelector
	for _, o := range opts {
		o.applySig(&sel)
	}
	sig, err := e.cm.resolveSignature("Engine.SetDispatchAnnotation", sel)
	if err != nil {
		return err
	}
	return e.cm.SetDispatchAnnotation(sig.Index(), key, value)
}

// DispatchAnnotation looks up an NPU/delegate dispatch annotation on the
// selected signature (defaulting to the primary signature).
func (e *Engine) DispatchAnnotation(key string, opts ...SignatureOption) (string, bool, error) {
	if !e.valid() {
		return "", false, ErrClosed
	}
	var sel sigSelector
	for _, o := range opts {
		o.applySig(&sel)
	}
	sig, err := e.cm.resolveSignature("Engine.DispatchAnnotation", sel)
	if err != nil {
		return "", false, err
	}
	return e.cm.DispatchAnnotation(sig.Index(), key)
}

// RemoveDispatchAnnotation removes an NPU/delegate dispatch annotation from the
// selected signature (defaulting to the primary signature).
func (e *Engine) RemoveDispatchAnnotation(key string, opts ...SignatureOption) error {
	if !e.valid() {
		return ErrClosed
	}
	var sel sigSelector
	for _, o := range opts {
		o.applySig(&sel)
	}
	sig, err := e.cm.resolveSignature("Engine.RemoveDispatchAnnotation", sel)
	if err != nil {
		return err
	}
	return e.cm.RemoveDispatchAnnotation(sig.Index(), key)
}

// Run executes inference once against named inputs (including shaped
// tensor.Tensor[T] values and dynamic shape overrides via WithInputShapes) and
// returns decoded outputs with resolved post-inference shapes.
func (e *Engine) Run(ctx context.Context, inputs Inputs, opts ...RunOption) (*Outputs, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	var cfg runConfig
	for _, o := range opts {
		if o != nil {
			o.applyRun(&cfg)
		}
	}
	sig, err := e.cm.resolveSignature("Engine.Run", cfg.sig)
	if err != nil {
		return nil, err
	}
	return e.state.runOneShot(ctx, "Engine.Run", sig, inputs, cfg, nil, true)
}

// NewRunner pre-allocates owned input and output TensorBuffers for repeated
// execution with zero steady-state heap allocations.
func (e *Engine) NewRunner(opts ...RunnerOption) (*Runner, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	var cfg runnerConfig
	for _, o := range opts {
		if o != nil {
			o.applyRunner(&cfg)
		}
	}
	sig, err := e.cm.resolveSignature("Engine.NewRunner", cfg.sig)
	if err != nil {
		return nil, err
	}
	return newOwnedRunner(&e.state, "Engine.NewRunner", sig, cfg.inputShapes)
}

// Do allocates a one-shot Runner with opts, passes it to fn, and closes it
// before returning.
func (e *Engine) Do(ctx context.Context, fn func(r *Runner) error, opts ...RunnerOption) (err error) {
	if !e.valid() {
		return ErrClosed
	}
	if fn == nil {
		return &Error{Op: "Engine.Do", Sentinel: ErrInvalidArgument, Msg: "nil callback"}
	}
	if ctx != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
	}
	r, err := e.NewRunner(opts...)
	if err != nil {
		return err
	}
	defer func() {
		err = errors.Join(err, r.Close())
	}()
	return fn(r)
}

func newOwnedRunner(state *shapeState, op string, sig *Signature, inputShapes map[string]tensor.Shape) (*Runner, error) {
	if len(inputShapes) > 0 {
		if err := validateInputShapes(op, sig, inputShapes); err != nil {
			return nil, err
		}
	}
	prevShapes := state.ensureActiveShapes(sig)
	targetShapes := cloneShapesSlice(prevShapes)
	for i, sp := range sig.inputs {
		if dims, ok := inputShapes[sp.Name]; ok {
			targetShapes[i] = dims.Clone()
		}
	}
	for i, sp := range sig.inputs {
		if targetShapes[i].IsDynamic() {
			return nil, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("dynamic input %q (%s) requires concrete shape via WithInputShapes", sp.Name, sp.Type.Shape.String()),
			}
		}
	}

	sigIdx := sig.Index()
	needApply := state.dirty[sigIdx] || !shapesSliceEqual(prevShapes, targetShapes)
	if !needApply && len(inputShapes) > 0 && len(state.activeOutTypes[sigIdx]) != len(sig.outputs) {
		needApply = true
	}
	if needApply {
		if rErr := state.applyInputShapes(sig, targetShapes); rErr != nil {
			return nil, rErr
		}
	}

	cm := state.cm
	inSpecs := sig.inputs
	outSpecs := sig.outputs

	inBufs, inErr := cm.CreateInputBuffers(sigIdx)
	if inErr != nil {
		return nil, inErr
	}
	outBufs, outErr := cm.CreateOutputBuffers(sigIdx)
	if outErr != nil {
		closeBuffers(inBufs)
		return nil, outErr
	}

	r, err := NewRunner(cm, sigIdx, inBufs, outBufs)
	if err != nil {
		closeBuffers(inBufs)
		closeBuffers(outBufs)
		return nil, err
	}
	r.ownedBufs = true
	r.sig = cloneSignatureWithResolvedShapes(sig, targetShapes, state.activeOutTypes[sigIdx], inBufs, outBufs)
	r.setTensorNames(specNames(inSpecs), specNames(outSpecs))
	return r, nil
}

func cloneSignatureWithResolvedShapes(sig *Signature, inShapes []tensor.Shape, outTypes []TensorType, inBufs, outBufs []*TensorBuffer) *Signature {
	resolved := resolveSignatureFromBuffers(sig, inBufs, outBufs)
	if resolved == nil {
		return nil
	}
	for i := range resolved.inputs {
		if i < len(inShapes) && !inShapes[i].IsDynamic() {
			resolved.inputs[i].Type.Shape = inShapes[i].Clone()
			resolved.inputs[i].Type.Unranked = false
		}
	}
	for i := range resolved.outputs {
		if i < len(outTypes) && !outTypes[i].Unranked && !outTypes[i].IsDynamic() {
			resolved.outputs[i].Type.Shape = outTypes[i].Shape.Clone()
			resolved.outputs[i].Type.HasStrides = outTypes[i].HasStrides
			resolved.outputs[i].Type.Strides = slices.Clone(outTypes[i].Strides)
			resolved.outputs[i].Type.Unranked = false
		}
	}
	return resolved
}

// NewInputBuffer allocates an optimal TensorBuffer for named input tensor.
// Pass WithSignature/WithSignatureIndex or WithShape to override defaults.
func (e *Engine) NewInputBuffer(name string, opts ...BufferOption) (*TensorBuffer, error) {
	return e.newNamedBuffer("Engine.NewInputBuffer", true, name, opts...)
}

// NewOutputBuffer allocates an optimal TensorBuffer for named output tensor.
// Pass WithSignature/WithSignatureIndex or WithShape to override defaults.
func (e *Engine) NewOutputBuffer(name string, opts ...BufferOption) (*TensorBuffer, error) {
	return e.newNamedBuffer("Engine.NewOutputBuffer", false, name, opts...)
}

func (e *Engine) newNamedBuffer(op string, isInput bool, name string, opts ...BufferOption) (*TensorBuffer, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	var cfg bufferConfig
	for _, o := range opts {
		if o != nil {
			o.applyBuffer(&cfg)
		}
	}
	sig, err := e.cm.resolveSignature(op, cfg.sig)
	if err != nil {
		return nil, err
	}

	var sp TensorSpec
	var idx int
	if isInput {
		sp, idx, err = sig.InputSpec(name)
	} else {
		sp, idx, err = sig.OutputSpec(name)
	}
	if err != nil {
		return nil, err
	}

	if !cfg.hasShape {
		if isInput {
			return e.cm.CreateInputBuffer(sig.Index(), idx)
		}
		return e.cm.CreateOutputBuffer(sig.Index(), idx)
	}
	if cfg.shape.IsDynamic() {
		return nil, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("WithShape contains dynamic dimension %s", cfg.shape.String()),
		}
	}
	tt := cloneTensorType(sp.Type)
	tt.Unranked = false
	tt.Shape = cfg.shape.Clone()
	tt.HasStrides = false
	tt.Strides = nil

	wantBytes, ok := tt.ByteSize()
	if !ok && tt.ElementType != ElementString {
		return nil, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("WithShape %s byte size overflows uint64", cfg.shape.String()),
		}
	}

	var reqs BufferRequirements
	var reqErr error
	if isInput {
		reqs, reqErr = e.cm.InputBufferRequirements(sig.Index(), idx)
	} else {
		reqs, reqErr = e.cm.OutputBufferRequirements(sig.Index(), idx)
	}
	if reqErr != nil {
		if !ok {
			return nil, reqErr
		}
		reqs = BufferRequirements{
			BufferSize:     wantBytes,
			SupportedTypes: []BufferType{BufferHostMemory},
		}
	}
	if ok && reqs.BufferSize < wantBytes {
		reqs.BufferSize = wantBytes
	}
	return NewBufferFromRequirements(e.env, tt, reqs)
}
