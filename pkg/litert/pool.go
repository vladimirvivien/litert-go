package litert

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type poolSlot struct {
	pool         *RunnerPool
	cm           *CompiledModel
	state        shapeState
	runner       *Runner
	runnerShapes []tensor.Shape
	inUse        atomic.Bool
}

func (s *poolSlot) close() error {
	if s == nil {
		return nil
	}
	var rErr, cmErr error
	if s.runner != nil {
		rErr = s.runner.closeInternal()
		s.runner = nil
		s.runnerShapes = nil
	}
	if s.cm != nil {
		cmErr = s.cm.Close()
	}
	return errors.Join(rErr, cmErr)
}

func closePoolSlots(slots []*poolSlot) error {
	errs := make([]error, 0, len(slots))
	for _, s := range slots {
		errs = append(errs, s.close())
	}
	return errors.Join(errs...)
}

// RunnerPool manages size independent CompiledModel and Runner slots sharing a
// parent Engine's Environment and Model weights for safe concurrent serving.
//
// Each slot executes on its own native interpreter without sharing mutable
// interpreter state across goroutines. When configuring CPU thread counts via
// WithPoolCompileOptions(WithCPUOptions(CPUOptions{NumThreads: k})), size
// poolSize * k <= runtime.GOMAXPROCS(0) to avoid XNNPACK thread oversubscription.
type RunnerPool struct {
	eng       *Engine
	sig       *Signature
	slots     []*poolSlot
	avail     chan *poolSlot
	closing   chan struct{}
	closed    atomic.Bool
	closeOnce sync.Once
	closeErr  error
}

// NewRunnerPool creates a concurrent pool of size independent execution slots
// sharing e's loaded Model weights and Environment.
func (e *Engine) NewRunnerPool(size int, opts ...PoolOption) (*RunnerPool, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	if size <= 0 {
		return nil, &Error{
			Op:       "Engine.NewRunnerPool",
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("pool size %d must be positive", size),
		}
	}

	var cfg poolConfig
	for _, o := range opts {
		if o != nil {
			o.applyPool(&cfg)
		}
	}
	sig, err := e.cm.resolveSignature("Engine.NewRunnerPool", cfg.sig)
	if err != nil {
		return nil, err
	}
	if err := validateInputShapes("Engine.NewRunnerPool", sig, cfg.inputShapes); err != nil {
		return nil, err
	}

	slotCfg := e.compileCfg.clone()
	for _, o := range cfg.compileOpts {
		if o != nil {
			o(&slotCfg)
		}
	}
	eagerRunner := hasConcreteShapes(sig, cfg.inputShapes)

	slots := make([]*poolSlot, 0, size)
	for range size {
		compileOpts, bErr := buildCompileOptions(e.cm.syms, &slotCfg)
		if bErr != nil {
			_ = closePoolSlots(slots)
			return nil, bErr
		}
		cm, cErr := Compile(e.env, e.model, compileOpts)
		_ = compileOpts.Close()
		if cErr != nil {
			_ = closePoolSlots(slots)
			return nil, cErr
		}
		slot := &poolSlot{
			cm: cm,
			state: shapeState{
				cm:             cm,
				activeShapes:   make(map[int][]tensor.Shape),
				activeOutTypes: make(map[int][]TensorType),
			},
		}
		if eagerRunner {
			r, rErr := newOwnedRunner(&slot.state, "Engine.NewRunnerPool", sig, cfg.inputShapes)
			if rErr != nil {
				_ = cm.Close()
				_ = closePoolSlots(slots)
				return nil, rErr
			}
			slot.runner = r
			slot.runnerShapes = cloneShapesSlice(slot.state.ensureActiveShapes(sig))
		}
		slots = append(slots, slot)
	}

	p := &RunnerPool{
		eng:     e,
		sig:     sig,
		slots:   slots,
		avail:   make(chan *poolSlot, size),
		closing: make(chan struct{}),
	}
	for _, s := range slots {
		s.pool = p
		if s.runner != nil {
			s.runner.slot = s
		}
	}
	if !e.registerPool(p) {
		_ = closePoolSlots(slots)
		return nil, ErrClosed
	}
	for _, s := range slots {
		p.avail <- s
	}
	trackHandle(p)
	return p, nil
}

func hasConcreteShapes(sig *Signature, inputShapes map[string]tensor.Shape) bool {
	for _, sp := range sig.inputs {
		if _, ok := inputShapes[sp.Name]; ok {
			continue
		}
		if sp.Type.IsDynamic() {
			return false
		}
	}
	return true
}

func (p *RunnerPool) acquireSlot(ctx context.Context) (*poolSlot, error) {
	if p == nil || p.closed.Load() {
		return nil, ErrClosed
	}
	if ctx != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
	}

	var slot *poolSlot
	select {
	case slot = <-p.avail:
	default:
		var done <-chan struct{}
		if ctx != nil {
			done = ctx.Done()
		}
		select {
		case slot = <-p.avail:
		case <-p.closing:
			return nil, ErrClosed
		case <-done:
			return nil, ctx.Err()
		}
	}
	if p.closed.Load() {
		p.avail <- slot
		return nil, ErrClosed
	}
	slot.inUse.Store(true)
	return slot, nil
}

func (p *RunnerPool) releaseSlot(slot *poolSlot) {
	if p == nil || slot == nil || slot.pool != p {
		return
	}
	if !slot.inUse.CompareAndSwap(true, false) {
		return
	}
	p.avail <- slot
}

// Acquire leases a pre-bound Runner from the pool for zero-allocation execution.
// Callers must return the Runner via Release once finished. If the pool was
// constructed for a dynamic-shape signature without WithInputShapes, pass
// WithInputShapes on NewRunnerPool or use RunnerPool.Run instead.
func (p *RunnerPool) Acquire(ctx context.Context) (*Runner, error) {
	slot, err := p.acquireSlot(ctx)
	if err != nil {
		return nil, err
	}
	if slot.runner == nil {
		p.releaseSlot(slot)
		return nil, &Error{
			Op:       "RunnerPool.Acquire",
			Sentinel: ErrInvalidArgument,
			Msg:      "dynamic signature requires WithInputShapes on NewRunnerPool before Acquire",
		}
	}
	return slot.runner, nil
}

// Release returns a Runner leased via Acquire back to the pool. Passing nil,
// a non-pooled Runner, or an already-released Runner is a safe no-op.
func (p *RunnerPool) Release(r *Runner) {
	if p == nil || r == nil || r.slot == nil || r.slot.pool != p {
		return
	}
	p.releaseSlot(r.slot)
}

// Do acquires a pooled Runner, passes it to fn, and guarantees Release on return.
func (p *RunnerPool) Do(ctx context.Context, fn func(r *Runner) error) error {
	if p == nil || p.closed.Load() {
		return ErrClosed
	}
	if fn == nil {
		return &Error{Op: "RunnerPool.Do", Sentinel: ErrInvalidArgument, Msg: "nil callback"}
	}
	r, err := p.Acquire(ctx)
	if err != nil {
		return err
	}
	defer p.Release(r)
	return fn(r)
}

// Run executes inference thread-safely on an acquired pool slot, reusing the
// slot's bound Runner and TensorBuffers when signature and input shapes match.
func (p *RunnerPool) Run(ctx context.Context, inputs Inputs, opts ...RunOption) (*Outputs, error) {
	if p == nil || p.closed.Load() {
		return nil, ErrClosed
	}
	var cfg runConfig
	for _, o := range opts {
		if o != nil {
			o.applyRun(&cfg)
		}
	}
	if cfg.runOpts != nil && !cfg.runOpts.valid() {
		return nil, ErrClosed
	}

	sig := p.sig
	if cfg.sig.hasKey || cfg.sig.hasIndex {
		resolved, err := p.eng.cm.resolveSignature("RunnerPool.Run", cfg.sig)
		if err != nil {
			return nil, err
		}
		sig = resolved
	}

	slot, err := p.acquireSlot(ctx)
	if err != nil {
		return nil, err
	}
	defer p.releaseSlot(slot)

	if sig.Index() == p.sig.Index() && canReusePooledRunner(sig, inputs) {
		return runSlotPooled(ctx, slot, sig, inputs, cfg)
	}

	out, err := slot.state.runOneShot(ctx, "RunnerPool.Run", sig, inputs, cfg)
	if err != nil {
		return nil, err
	}
	if sig.Index() == p.sig.Index() && slot.runner != nil {
		if active := slot.state.activeShapes[sig.Index()]; len(active) > 0 && !shapesSliceEqual(slot.runnerShapes, active) {
			if rErr := rebuildSlotRunner(slot, sig, active); rErr != nil {
				return nil, rErr
			}
		}
	}
	return out, nil
}

func canReusePooledRunner(sig *Signature, inputs Inputs) bool {
	for _, sp := range sig.inputs {
		if sp.Type.ElementType == ElementString {
			return false
		}
		if _, isBuf := inputs[sp.Name].(*TensorBuffer); isBuf {
			return false
		}
	}
	return true
}

func rebuildSlotRunner(slot *poolSlot, sig *Signature, targetShapes []tensor.Shape) error {
	if !shapesSliceEqual(slot.state.ensureActiveShapes(sig), targetShapes) {
		if rErr := slot.state.applyInputShapes(sig, targetShapes); rErr != nil {
			return rErr
		}
	}
	if slot.runner != nil {
		_ = slot.runner.closeInternal()
		slot.runner = nil
		slot.runnerShapes = nil
	}
	newR, err := newOwnedRunner(&slot.state, "RunnerPool.Run", sig, nil)
	if err != nil {
		return err
	}
	newR.slot = slot
	slot.runner = newR
	slot.runnerShapes = cloneShapesSlice(targetShapes)
	return nil
}

func runSlotPooled(ctx context.Context, slot *poolSlot, sig *Signature, inputs Inputs, cfg runConfig) (*Outputs, error) {
	_, targetShapes, err := slot.state.resolveTargetShapes("RunnerPool.Run", sig, inputs, cfg.inputShapes)
	if err != nil {
		return nil, err
	}
	if slot.runner == nil || !shapesSliceEqual(slot.runnerShapes, targetShapes) {
		if rErr := rebuildSlotRunner(slot, sig, targetShapes); rErr != nil {
			return nil, rErr
		}
	}

	r := slot.runner
	for i, sp := range sig.inputs {
		if wErr := writeNamedInput("RunnerPool.Run", r.inBufs[i], sp.Name, inputs[sp.Name]); wErr != nil {
			return nil, wErr
		}
	}

	var runErr error
	if cfg.runOpts != nil {
		runErr = r.RunWithOptions(ctx, cfg.runOpts)
	} else {
		runErr = r.Run(ctx)
	}
	if runErr != nil {
		return nil, runErr
	}
	return readOutputsFromBuffers(r.outBufs, sig.outputs, slot.state.activeOutTypes[sig.Index()])
}

// Size returns the configured slot capacity of the pool.
func (p *RunnerPool) Size() int {
	if p == nil {
		return 0
	}
	return len(p.slots)
}

// Available returns the approximate number of idle slots currently available.
func (p *RunnerPool) Available() int {
	if p == nil || p.closed.Load() {
		return 0
	}
	return len(p.avail)
}

// Signature returns the signature metadata shared by the pool, or nil if closed.
func (p *RunnerPool) Signature() *Signature {
	if p == nil || p.closed.Load() {
		return nil
	}
	return p.sig
}

// ParsedMetadata reads and parses the embedded "TFLITE_METADATA" FlatBuffer
// from the pool's underlying model.
func (p *RunnerPool) ParsedMetadata() (*ModelMetadata, error) {
	if p == nil || p.closed.Load() {
		return nil, ErrClosed
	}
	if p.eng == nil {
		return nil, ErrClosed
	}
	return p.eng.ParsedMetadata()
}

// Close stops accepting new acquisitions, waits until every leased Runner is
// returned via Release, and destroys every slot's Runner and CompiledModel.
func (p *RunnerPool) Close() error {
	if p == nil {
		return nil
	}
	p.closeOnce.Do(func() {
		p.closed.Store(true)
		close(p.closing)
		for range p.slots {
			<-p.avail
		}
		p.closeErr = closePoolSlots(p.slots)
		p.eng.unregisterPool(p)
		untrackHandle(p)
	})
	return p.closeErr
}
