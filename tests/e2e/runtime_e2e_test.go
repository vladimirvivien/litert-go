package e2e_test

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestE2EStaticAndQuantizedEngineAPI(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	// Verify loader & libfetch discovery helpers against the active runtime.
	if resolved, resolvedDir, err := loader.Resolve(libDir); err != nil || resolved == "" || resolvedDir == "" {
		t.Fatalf("loader.Resolve(%q) = (%q, %q), %v", libDir, resolved, resolvedDir, err)
	}
	if abi, err := litert.RuntimeABIVersion(); err != nil || abi == "" {
		t.Fatalf("RuntimeABIVersion() = %q, %v", abi, err)
	}
	if plat, err := libfetch.Platform(); err != nil || plat == "" {
		t.Fatalf("libfetch.Platform() = %q, %v", plat, err)
	}

	ctx := t.Context()

	// 1. Open from file + one-shot Engine.Run with flat slice and shaped tensor.Tensor[float32].
	eng, err := litert.Open(ctx, testdataFixture(t, "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithCacheDir(t.TempDir()),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("litert.Open: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	sig := eng.DefaultSignature()
	if sig == nil || len(sig.Inputs()) != 1 || len(sig.Outputs()) != 1 {
		t.Fatalf("unexpected DefaultSignature: %v", sig)
	}
	inSpec, err := sig.Input(0)
	if err != nil {
		t.Fatal(err)
	}
	outSpec, err := sig.Output(0)
	if err != nil {
		t.Fatal(err)
	}
	n, ok := inSpec.Type.NumElements()
	if !ok || n <= 0 {
		t.Fatalf("expected static input size, got %v", inSpec.Type.Shape)
	}

	rawIn := make([]float32, n)
	for i := range rawIn {
		rawIn[i] = 3.0
	}
	if vErr := sig.ValidateInputs(litert.Inputs{inSpec.Name: rawIn}); vErr != nil {
		t.Fatalf("ValidateInputs: %v", vErr)
	}

	outs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: rawIn})
	if err != nil {
		t.Fatalf("Engine.Run(slice): %v", err)
	}
	if len(outs.Names()) != 1 || outs.Names()[0] != outSpec.Name {
		t.Fatalf("Outputs.Names() = %v, want [%s]", outs.Names(), outSpec.Name)
	}
	outTensor, err := outs.Tensor[float32](outSpec.Name)
	if err != nil {
		t.Fatalf("Outputs.Tensor: %v", err)
	}
	wantVal := float32(1.0 / math.Sqrt(float64(n)))
	if math.Abs(float64(outTensor.Data[0]-wantVal)) > 1e-4 {
		t.Fatalf("L2 norm output[0] = %v, want ~%v", outTensor.Data[0], wantVal)
	}

	// Verify OpenBytes with in-memory model data and shaped tensor.Tensor input.
	modelBytes, err := os.ReadFile(testdataFixture(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	engMem, err := litert.OpenBytes(ctx, modelBytes,
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("litert.OpenBytes: %v", err)
	}
	defer func() {
		if cErr := engMem.Close(); cErr != nil {
			t.Errorf("engMem.Close: %v", cErr)
		}
	}()

	shapedIn, err := tensor.New(rawIn, inSpec.Type.Shape...)
	if err != nil {
		t.Fatal(err)
	}
	memOuts, err := engMem.Run(ctx, litert.Inputs{inSpec.Name: shapedIn})
	if err != nil {
		t.Fatalf("OpenBytes Engine.Run(Tensor): %v", err)
	}
	memSlice, err := memOuts.FirstSlice[float32]()
	if err != nil || len(memSlice) != n || math.Abs(float64(memSlice[0]-wantVal)) > 1e-4 {
		t.Fatalf("OpenBytes output = len %d first=%v err=%v", len(memSlice), memSlice[0], err)
	}

	// 2. Quantized model E2E (inspection + affine quantize/dequantize + execution).
	qEng, err := litert.Open(ctx, testdataFixture(t, "simple_quantized_ops.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open quantized model: %v", err)
	}
	defer func() {
		if cErr := qEng.Close(); cErr != nil {
			t.Errorf("qEng.Close: %v", cErr)
		}
	}()

	qSig := qEng.DefaultSignature()
	qInputs := make(litert.Inputs, len(qSig.Inputs()))
	for _, sp := range qSig.Inputs() {
		elems, elemOK := sp.Type.NumElements()
		if !elemOK || elems <= 0 {
			t.Fatalf("unexpected quantized input spec %v", sp)
		}
		qInputs[sp.Name] = makeZeroTypedSlice(t, sp.Type.ElementType, elems, sp.Quantization)
	}
	qOuts, err := qEng.Run(ctx, qInputs)
	if err != nil {
		t.Fatalf("quantized Engine.Run: %v", err)
	}
	if len(qOuts.Names()) != len(qSig.Outputs()) {
		t.Fatalf("quantized outputs = %v, want %d", qOuts.Names(), len(qSig.Outputs()))
	}
}

func makeZeroTypedSlice(t *testing.T, et litert.ElementType, n int, q litert.Quantization) any {
	t.Helper()
	zeros := make([]float32, n)
	switch et {
	case litert.ElementFloat32:
		return zeros
	case litert.ElementUInt8:
		if q.Type == litert.QuantPerTensor && q.Scale > 0 {
			vals, err := tensor.QuantizeUint8(zeros, tensor.QuantParams{Scale: q.Scale, ZeroPoint: q.ZeroPoint})
			if err != nil {
				t.Fatal(err)
			}
			return vals
		}
		return make([]uint8, n)
	case litert.ElementInt8:
		if q.Type == litert.QuantPerTensor && q.Scale > 0 {
			vals, err := tensor.QuantizeInt8(zeros, tensor.QuantParams{Scale: q.Scale, ZeroPoint: q.ZeroPoint})
			if err != nil {
				t.Fatal(err)
			}
			return vals
		}
		return make([]int8, n)
	case litert.ElementInt16:
		return make([]int16, n)
	case litert.ElementInt32:
		return make([]int32, n)
	default:
		t.Fatalf("unsupported fixture element type %s", et)
		return nil
	}
}

func TestE2EMultiSignatureOptionsAndMetrics(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	bufMode := litert.ErrorReporterBuffer
	eng, err := litert.Open(ctx, testdataFixture(t, "reverse_signature_model.tflite"),
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithRuntimeOptions(litert.RuntimeOptions{
			EnableProfiling:   new(true),
			ErrorReporterMode: &bufMode,
		}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open multi-signature model: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	sigs := eng.Signatures()
	if len(sigs) == 0 {
		t.Fatal("expected named signatures on reverse_signature_model.tflite")
	}

	// Verify Signature(key) lookup and Model.SignatureAt(i) consistency.
	for i, s := range sigs {
		byKey, kErr := eng.Signature(s.Key())
		if kErr != nil || byKey.Index() != s.Index() {
			t.Fatalf("eng.Signature(%q) = %v, %v", s.Key(), byKey, kErr)
		}
		atIdx, aErr := eng.Model().SignatureAt(i)
		if aErr != nil || atIdx.Key() != s.Key() {
			t.Fatalf("Model.SignatureAt(%d) = %v, %v", i, atIdx, aErr)
		}
	}

	targetSig := sigs[0]
	inElems, ok := targetSig.Inputs()[0].Type.NumElements()
	if !ok || inElems <= 0 {
		inElems = 1
	}
	x := make([]float32, inElems)
	y := make([]float32, inElems)
	for i := range inElems {
		x[i] = 4.0
		y[i] = 7.0
	}

	// Execute via Engine.Run with WithSignature and per-run Options.
	runOpts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runOpts.Close() }()

	outs, err := eng.Run(ctx,
		litert.Inputs{"x": x, "y": y},
		litert.WithSignature(targetSig.Key()),
		litert.WithRunOptions(runOpts),
	)
	if err != nil {
		t.Fatalf("Engine.Run(WithSignature): %v", err)
	}
	sumSlice, err := outs.Slice[float32]("sum")
	if err != nil || len(sumSlice) != inElems || sumSlice[0] != 11.0 {
		t.Fatalf("sum = %v, %v; want 11.0", sumSlice, err)
	}
	prodSlice, err := outs.Slice[float32]("prod")
	if err != nil || len(prodSlice) != inElems || prodSlice[0] != 28.0 {
		t.Fatalf("prod = %v, %v; want 28.0", prodSlice, err)
	}

	// Execute via Engine.Do with WithSignatureIndex and named buffer lookup.
	if err = eng.Do(ctx, func(r *litert.Runner) error {
		if wErr := r.InputByName("x").WriteSlice(x); wErr != nil {
			return wErr
		}
		if wErr := r.InputByName("y").WriteSlice(y); wErr != nil {
			return wErr
		}
		if rErr := r.RunWithOptions(ctx, runOpts); rErr != nil {
			return rErr
		}
		gotSum, rdErr := r.OutputByName("sum").ReadSlice[float32]()
		if rdErr != nil {
			return rdErr
		}
		if len(gotSum) != inElems || gotSum[0] != 11.0 {
			return errors.New("unexpected sum in Engine.Do")
		}
		return nil
	}, litert.WithSignatureIndex(targetSig.Index())); err != nil {
		t.Fatalf("Engine.Do(WithSignatureIndex): %v", err)
	}

	// Inspect metrics, error buffer, and profiler on CompiledModel.
	cm := eng.CompiledModel()
	if _, fErr := cm.FullyAccelerated(); fErr != nil {
		t.Fatalf("FullyAccelerated: %v", fErr)
	}
	if _, nErr := cm.NonCPUFullyAccelerated(); nErr != nil {
		t.Fatalf("NonCPUFullyAccelerated: %v", nErr)
	}
	if _, dErr := cm.LastInferenceDuration(); dErr != nil {
		t.Fatalf("LastInferenceDuration: %v", dErr)
	}
	if dm, dmErr := cm.DelegationMetrics(); dmErr != nil || dm.TotalNodeCount <= 0 {
		t.Fatalf("DelegationMetrics = %+v, %v", dm, dmErr)
	}
	if _, eErr := cm.Errors(); eErr != nil {
		t.Fatalf("CompiledModel.Errors: %v", eErr)
	}
	if cErr := cm.ClearErrors(); cErr != nil {
		t.Fatalf("CompiledModel.ClearErrors: %v", cErr)
	}
	if prof, pErr := cm.Profiler(); pErr == nil && prof != nil {
		_ = prof.Start()
		_ = prof.Stop()
		_, _ = prof.NumEvents()
		_, _ = prof.Summary()
		_ = prof.Reset()
	}
}

func TestE2EDynamicShapesAcrossAllExecutors(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()
	eng, err := litert.Open(ctx, testdataFixture(t, "simple_add_dynamic_shape.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open dynamic model: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	// 1. Fresh dynamic engine rejects unshaped/partial NewRunner, but allows NewInputBuffer(WithShape).
	if _, rErr := eng.NewRunner(); !errors.Is(rErr, litert.ErrInvalidArgument) {
		t.Fatalf("unshaped NewRunner: expected ErrInvalidArgument, got %v", rErr)
	}
	if _, rErr := eng.NewRunner(litert.WithInputShape("arg0", 2, 3)); !errors.Is(rErr, litert.ErrInvalidArgument) {
		t.Fatalf("partial NewRunner: expected ErrInvalidArgument, got %v", rErr)
	}
	sizedBuf, err := eng.NewInputBuffer("arg0", litert.WithShape(3, 5))
	if err != nil {
		t.Fatalf("NewInputBuffer(WithShape): %v", err)
	}
	if ps, psErr := sizedBuf.PackedSize(); psErr != nil || ps != 15*4 {
		_ = sizedBuf.Close()
		t.Fatalf("sizedBuf.PackedSize = %d, %v; want 60", ps, psErr)
	}
	if cErr := sizedBuf.Close(); cErr != nil {
		t.Fatalf("sizedBuf.Close: %v", cErr)
	}

	// 2. Engine.Run resizing consecutively across multiple shapes.
	for _, dims := range []tensor.Shape{{2, 3}, {4, 5}, {3, 2}} {
		count, _ := dims.NumElements()
		a := make([]float32, count)
		b := make([]float32, count)
		for i := range count {
			a[i] = float32(i)
			b[i] = 10
		}
		tA, _ := tensor.New(a, dims...)
		tB, _ := tensor.New(b, dims...)
		out, rErr := eng.Run(ctx, litert.Inputs{"arg0": tA, "arg1": tB})
		if rErr != nil {
			t.Fatalf("Engine.Run(%s): %v", dims, rErr)
		}
		res, tErr := out.FirstTensor[float32]()
		if tErr != nil || !res.Shape.Equal(dims) || res.Data[count-1] != float32(count-1+10) {
			t.Fatalf("Engine.Run(%s) result = shape %v last=%v err=%v", dims, res.Shape, res.Data[count-1], tErr)
		}
	}

	// 3. Engine.NewRunner with WithInputShape reports concrete Runner.Signature() and runs with ViewWrite/ReadTensor.
	runner, err := eng.NewRunner(
		litert.WithInputShape("arg0", 2, 4),
		litert.WithInputShape("arg1", 2, 4),
	)
	if err != nil {
		t.Fatalf("NewRunner(WithInputShape): %v", err)
	}
	defer func() { _ = runner.Close() }()

	if !runner.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 4}) {
		t.Fatalf("runner.Signature() output shape = %v, want [2, 4]", runner.Signature().Outputs()[0].Type.Shape)
	}
	if wErr := runner.Input(0).ViewWrite(func(dst []float32) error {
		for i := range dst {
			dst[i] = float32(i)
		}
		return nil
	}); wErr != nil {
		t.Fatal(wErr)
	}
	if wErr := runner.Input(1).WriteSlice([]float32{1, 1, 1, 1, 1, 1, 1, 1}); wErr != nil {
		t.Fatal(wErr)
	}
	if rErr := runner.Run(ctx); rErr != nil {
		t.Fatal(rErr)
	}
	rTen, err := runner.Output(0).ReadTensor[float32]()
	if err != nil || !rTen.Shape.Equal(tensor.Shape{2, 4}) || rTen.Data[7] != 8 {
		t.Fatalf("ReadTensor = %+v, %v", rTen, err)
	}

	// 4. Pre-shaped RunnerPool + concurrent Acquire/Do/Run + baseline restoration.
	pool, err := eng.NewRunnerPool(2,
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
		litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 1})),
	)
	if err != nil {
		t.Fatalf("NewRunnerPool(shaped): %v", err)
	}
	defer func() {
		if cErr := pool.Close(); cErr != nil {
			t.Errorf("pool.Close: %v", cErr)
		}
	}()

	if !pool.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 3}) {
		t.Fatalf("pool.Signature() output = %v, want [2, 3]", pool.Signature().Outputs()[0].Type.Shape)
	}

	var wg sync.WaitGroup
	for g := range 6 {
		wg.Go(func() {
			if g%2 == 0 {
				// Alternate between baseline Acquire/Do and dynamically resized pool.Do under -race.
				dErr := pool.Do(ctx, func(r *litert.Runner) error {
					if !r.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{2, 3}) {
						return errors.New("expected baseline [2, 3]")
					}
					if wErr := r.Input(0).WriteSlice([]float32{1, 2, 3, 4, 5, 6}); wErr != nil {
						return wErr
					}
					if wErr := r.Input(1).WriteSlice([]float32{1, 1, 1, 1, 1, 1}); wErr != nil {
						return wErr
					}
					if rErr := r.Run(ctx); rErr != nil {
						return rErr
					}
					got, rdErr := r.Output(0).ReadSlice[float32]()
					if rdErr != nil || len(got) != 6 || got[5] != 7 {
						return errors.New("unexpected baseline pool.Do result")
					}
					return nil
				})
				if dErr != nil {
					t.Errorf("baseline pool.Do worker %d: %v", g, dErr)
				}
			} else {
				dErr := pool.Do(ctx, func(r *litert.Runner) error {
					if !r.Signature().Outputs()[0].Type.Shape.Equal(tensor.Shape{3, 4}) {
						return errors.New("expected resized [3, 4]")
					}
					inA := make([]float32, 12)
					inB := make([]float32, 12)
					for i := range 12 {
						inA[i] = float32(i)
						inB[i] = 2
					}
					if wErr := r.Input(0).WriteSlice(inA); wErr != nil {
						return wErr
					}
					if wErr := r.Input(1).WriteSlice(inB); wErr != nil {
						return wErr
					}
					if rErr := r.Run(ctx); rErr != nil {
						return rErr
					}
					got, rdErr := r.Output(0).ReadSlice[float32]()
					if rdErr != nil || len(got) != 12 || got[11] != 13 {
						return errors.New("unexpected dynamic pool.Do result")
					}
					return nil
				}, litert.WithInputShape("arg0", 3, 4), litert.WithInputShape("arg1", 3, 4))
				if dErr != nil {
					t.Errorf("dynamic pool.Do worker %d: %v", g, dErr)
				}
			}
		})
	}
	wg.Wait()
}

func TestE2ELowLevelAsyncZeroCopyAndCancellation(t *testing.T) {
	requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()

	env, err := litert.NewEnvironment(
		litert.EnvIntOption(litert.EnvMinLoggerSeverity, int64(litert.LogWarning)),
	)
	if err != nil {
		t.Fatalf("NewEnvironment: %v", err)
	}
	defer func() {
		if cErr := env.Close(); cErr != nil {
			t.Errorf("env.Close: %v", cErr)
		}
	}()

	model, err := litert.OpenModelFromFile(env, testdataFixture(t, "simple_add_dynamic_shape.tflite"))
	if err != nil {
		t.Fatalf("OpenModelFromFile: %v", err)
	}
	defer func() {
		if cErr := model.Close(); cErr != nil {
			t.Errorf("model.Close: %v", cErr)
		}
	}()

	opts, err := litert.NewOptions(litert.AccelCPU)
	if err != nil {
		t.Fatalf("NewOptions: %v", err)
	}
	if addErr := opts.AddCPUOptions(litert.CPUOptions{NumThreads: 2}); addErr != nil {
		_ = opts.Close()
		t.Fatalf("AddCPUOptions: %v", addErr)
	}

	cm, compileErr := litert.Compile(env, model, opts)
	_ = opts.Close()
	if compileErr != nil {
		t.Fatalf("Compile: %v", compileErr)
	}
	defer func() {
		if cErr := cm.Close(); cErr != nil {
			t.Errorf("cm.Close: %v", cErr)
		}
	}()

	sig, err := model.DefaultSignature()
	if err != nil {
		t.Fatal(err)
	}
	dims := tensor.Shape{2, 3}
	for i := range sig.Inputs() {
		if rErr := cm.ResizeInputNonStrict(sig.Index(), i, dims); rErr != nil {
			t.Fatalf("ResizeInputNonStrict(%d): %v", i, rErr)
		}
	}
	outLayouts, err := cm.OutputLayouts(sig.Index(), true)
	if err != nil || len(outLayouts) != 1 || !outLayouts[0].Shape.Equal(dims) {
		t.Fatalf("OutputLayouts = %+v, %v", outLayouts, err)
	}
	inLayout, err := cm.InputLayout(sig.Index(), 0)
	if err != nil || !inLayout.Shape.Equal(dims) {
		t.Fatalf("InputLayout = %+v, %v", inLayout, err)
	}

	// Zero-copy HostBuffer[float32] + Buffer.Duplicate() + RunAsync.
	in0, err := litert.AllocHostBuffer[float32](dims...)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = in0.Close() }()

	in1, err := litert.AllocHostBuffer[float32](dims...)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = in1.Close() }()

	outHB, err := litert.AllocHostBuffer[float32](dims...)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = outHB.Close() }()

	for i := range 6 {
		in0.Data()[i] = float32(i + 1)
		in1.Data()[i] = 100
	}
	dupIn0, err := in0.Buffer().Duplicate()
	if err != nil {
		t.Fatalf("Duplicate: %v", err)
	}
	defer func() { _ = dupIn0.Close() }()

	async, err := cm.RunAsync(ctx, sig.Index(),
		[]*litert.TensorBuffer{dupIn0, in1.Buffer()},
		[]*litert.TensorBuffer{outHB.Buffer()},
	)
	if err != nil {
		t.Fatalf("CompiledModel.RunAsync: %v", err)
	}
	if async {
		if wErr := outHB.Buffer().Wait(-1); wErr != nil {
			t.Fatalf("TensorBuffer.Wait: %v", wErr)
		}
	}
	if got := outHB.Data(); !slices.Equal(got, []float32{101, 102, 103, 104, 105, 106}) {
		t.Fatalf("zero-copy RunAsync output = %v", got)
	}

	// Context cancellation & DeadlineExceeded preservation.
	canceledCtx, cancelFn := context.WithCancel(ctx)
	cancelFn()
	if cErr := cm.Run(canceledCtx, sig.Index(),
		[]*litert.TensorBuffer{in0.Buffer(), in1.Buffer()},
		[]*litert.TensorBuffer{outHB.Buffer()},
	); !errors.Is(cErr, litert.ErrCancelled) || !errors.Is(cErr, context.Canceled) {
		t.Fatalf("canceled Run: expected ErrCancelled+Canceled, got %v", cErr)
	}

	// String tensor codec round-trip.
	stringsIn := []string{"hello", "", "litert-go"}
	encoded, err := litert.EncodeStringTensor(stringsIn)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := litert.DecodeStringTensor(encoded)
	if err != nil || !slices.Equal(decoded, stringsIn) {
		t.Fatalf("string tensor round-trip = %v, %v", decoded, err)
	}
}

func TestE2ECleanupAndEnvironmentHygiene(t *testing.T) {
	// Verify ephemeral scratch directories and cache files created during E2E
	// subtests are completely removed once the subtest finishes.
	var createdPath string
	t.Run("ephemeral_workspace", func(t *testing.T) {
		dir := t.TempDir()
		createdPath = filepath.Join(dir, "ephemeral_model.tflite")
		if err := os.WriteFile(createdPath, []byte("stub"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(createdPath); err != nil {
			t.Fatalf("expected temp file to exist during subtest: %v", err)
		}
	})
	if _, err := os.Stat(createdPath); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected temp file %q to be cleaned up after subtest, stat err=%v", createdPath, err)
	}
}
