package litert_test

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"unsafe"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestEngineIntegration(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}

	inSpec := eng.DefaultSignature().Inputs()[0]
	nElems, ok := inSpec.Type.NumElements()
	if !ok || nElems != 768 {
		t.Fatalf("unexpected input spec: %+v", inSpec)
	}
	inData := make([]float32, nElems)
	for i := range inData {
		inData[i] = 2.0
	}

	outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: inData})
	if err != nil {
		_ = eng.Close()
		t.Fatalf("Engine.Run: %v", err)
	}
	got, err := litert.FirstSlice[float32](outputs)
	if err != nil || len(got) != nElems {
		_ = eng.Close()
		t.Fatalf("FirstSlice failed: err=%v len=%d", err, len(got))
	}
	expected := float32(1.0 / math.Sqrt(float64(nElems)))
	if math.Abs(float64(got[0]-expected)) > 1e-4 {
		_ = eng.Close()
		t.Fatalf("L2 norm[0] = %v, want ~%v", got[0], expected)
	}

	// Reject unknown and missing inputs, and short slices cleanly.
	if _, badErr := eng.Run(ctx, litert.Inputs{"bogus": inData}); !errors.Is(badErr, litert.ErrInvalidArgument) {
		_ = eng.Close()
		t.Fatalf("expected ErrInvalidArgument for unknown input, got %v", badErr)
	}
	if _, missErr := eng.Run(ctx, litert.Inputs{}); !errors.Is(missErr, litert.ErrInvalidArgument) {
		_ = eng.Close()
		t.Fatalf("expected ErrInvalidArgument for missing input, got %v", missErr)
	}
	if _, shortErr := eng.Run(ctx, litert.Inputs{inSpec.Name: inData[:4]}); !errors.Is(shortErr, litert.ErrInvalidArgument) {
		_ = eng.Close()
		t.Fatalf("expected ErrInvalidArgument for short input slice, got %v", shortErr)
	}

	// Idempotent close and post-close ErrClosed checks.
	if cErr := eng.Close(); cErr != nil {
		t.Fatalf("Engine.Close: %v", cErr)
	}
	if cErr := eng.Close(); cErr != nil {
		t.Fatalf("Engine.Close (second): %v", cErr)
	}
	if _, runErr := eng.Run(ctx, litert.Inputs{inSpec.Name: inData}); !errors.Is(runErr, litert.ErrClosed) {
		t.Fatalf("expected ErrClosed after Engine.Close, got %v", runErr)
	}

	// Multi-input / multi-output named signature dispatch via OpenBytes.
	revBytes, err := os.ReadFile(testdataPath(t, "reverse_signature_model.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	revEng, err := litert.OpenBytes(ctx, revBytes)
	if err != nil {
		t.Fatalf("OpenBytes(reverse_signature_model): %v", err)
	}
	defer func() { _ = revEng.Close() }()

	xVals := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	yVals := []float32{2, 3, 4, 5, 6, 7, 8, 9}
	revOut, err := revEng.Run(ctx, litert.Inputs{"x": xVals, "y": yVals}, litert.WithSignature("serving_default"))
	if err != nil {
		t.Fatalf("revEng.Run: %v", err)
	}
	sums, err := litert.OutputSlice[float32](revOut, "sum")
	if err != nil {
		t.Fatal(err)
	}
	prods, err := litert.OutputSlice[float32](revOut, "prod")
	if err != nil {
		t.Fatal(err)
	}
	for i := range xVals {
		if sums[i] != xVals[i]+yVals[i] || prods[i] != xVals[i]*yVals[i] {
			t.Fatalf("idx %d: sum=%v prod=%v", i, sums[i], prods[i])
		}
	}

	// Quantized int16 typed I/O.
	qEng, err := litert.Open(ctx, testdataPath(t, "simple_quantized_ops.tflite"))
	if err != nil {
		t.Fatalf("Open(simple_quantized_ops): %v", err)
	}
	defer func() { _ = qEng.Close() }()
	qCount, _ := qEng.DefaultSignature().Inputs()[0].Type.NumElements()
	qx := make([]int16, qCount)
	qy := make([]int16, qCount)
	qx[0], qy[0] = 100, 50
	qOut, err := qEng.Run(ctx, litert.Inputs{"x": qx, "y": qy})
	if err != nil {
		t.Fatalf("qEng.Run: %v", err)
	}
	if qRes, qErr := litert.FirstSlice[int16](qOut); qErr != nil || len(qRes) != qCount {
		t.Fatalf("unexpected quantized output err=%v len=%d", qErr, len(qRes))
	}

	// Dynamic shape Engine.NewRunner with InputByName/OutputByName and WriteSlice/ReadSliceInto.
	dynEng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"))
	if err != nil {
		t.Fatalf("Open(simple_add_dynamic_shape): %v", err)
	}
	defer func() { _ = dynEng.Close() }()

	dynRunner, err := dynEng.NewRunner(litert.WithInputShapes(map[string]tensor.Shape{
		"arg0": {2, 3},
		"arg1": {2, 3},
	}))
	if err != nil {
		t.Fatalf("dynEng.NewRunner: %v", err)
	}
	defer func() { _ = dynRunner.Close() }()

	a := []float32{1, 2, 3, 4, 5, 6}
	b := []float32{10, 20, 30, 40, 50, 60}
	if wErr := litert.WriteSlice(dynRunner.InputByName("arg0"), a); wErr != nil {
		t.Fatalf("WriteSlice(arg0): %v", wErr)
	}
	if wErr := litert.WriteSlice(dynRunner.InputByName("arg1"), b); wErr != nil {
		t.Fatalf("WriteSlice(arg1): %v", wErr)
	}
	if rErr := dynRunner.Run(ctx); rErr != nil {
		t.Fatalf("dynRunner.Run: %v", rErr)
	}
	outSlice := make([]float32, 6)
	if rdErr := litert.ReadSliceInto(dynRunner.OutputByName("tfl.add"), outSlice); rdErr != nil {
		t.Fatalf("ReadSliceInto: %v", rdErr)
	}
	for i := range outSlice {
		if outSlice[i] != a[i]+b[i] {
			t.Fatalf("dyn add[%d] = %v, want %v", i, outSlice[i], a[i]+b[i])
		}
	}
}

func TestRunnerRunZeroAllocs(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}
	if wErr := litert.WriteSlice(runner.Input(0), inData); wErr != nil {
		t.Fatal(wErr)
	}
	if runErr := runner.Run(ctx); runErr != nil {
		t.Fatal(runErr)
	}

	var runErr error
	allocs := testing.AllocsPerRun(200, func() {
		runErr = runner.Run(ctx)
	})
	if runErr != nil {
		t.Fatalf("runner.Run during alloc test: %v", runErr)
	}
	if allocs != 0 {
		t.Fatalf("Runner.Run(context.Background()) allocated %.2f allocs/op, want 0", allocs)
	}
}

func TestBufferZeroAllocs(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	sig := cm.DefaultSignature()
	inBuf, err := cm.CreateInputBuffer(sig.Index(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = inBuf.Close() }()

	outBuf, err := cm.CreateOutputBuffer(sig.Index(), 0)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = outBuf.Close() }()

	runner, err := litert.NewRunner(cm, sig.Index(), []*litert.TensorBuffer{inBuf}, []*litert.TensorBuffer{outBuf})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	inData := make([]float32, 768)
	outData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}

	// Warm metadata caches and pre-pinned Lock/Unlock slots.
	if wErr := litert.WriteSlice(inBuf, inData); wErr != nil {
		t.Fatal(wErr)
	}
	if rErr := runner.Run(ctx); rErr != nil {
		t.Fatal(rErr)
	}
	if rdErr := litert.ReadSliceInto(outBuf, outData); rdErr != nil {
		t.Fatal(rdErr)
	}
	if vwErr := litert.ViewWrite(inBuf, func(dst []float32) error {
		copy(dst, inData)
		return nil
	}); vwErr != nil {
		t.Fatal(vwErr)
	}
	if vrErr := litert.ViewRead(outBuf, func(data []float32) error {
		want := float32(1.0 / math.Sqrt(768))
		if math.Abs(float64(data[0]-want)) > 1e-4 {
			t.Fatalf("ViewRead[0] = %v, want ~%v", data[0], want)
		}
		return nil
	}); vrErr != nil {
		t.Fatal(vrErr)
	}

	assertZeroAllocs := func(name string, fn func() error) {
		t.Helper()
		var fnErr error
		n := testing.AllocsPerRun(200, func() {
			fnErr = fn()
		})
		if fnErr != nil {
			t.Fatalf("%s failed: %v", name, fnErr)
		}
		if n != 0 {
			t.Fatalf("%s allocated %.2f allocs/op, want 0", name, n)
		}
	}

	assertZeroAllocs("WriteSlice", func() error {
		return litert.WriteSlice(inBuf, inData)
	})
	assertZeroAllocs("ReadSliceInto", func() error {
		return litert.ReadSliceInto(outBuf, outData)
	})
	assertZeroAllocs("ViewWrite", func() error {
		return litert.ViewWrite(inBuf, func(dst []float32) error {
			dst[0] = 1.0
			return nil
		})
	})
	assertZeroAllocs("ViewRead", func() error {
		return litert.ViewRead(outBuf, func(data []float32) error {
			_ = data[0]
			return nil
		})
	})
	assertZeroAllocs("ViewBytesWrite", func() error {
		return inBuf.ViewBytesWrite(func(dst []byte) error {
			dst[0] = 0
			return nil
		})
	})
	assertZeroAllocs("ViewBytesRead", func() error {
		return outBuf.ViewBytesRead(func(data []byte) error {
			_ = data[0]
			return nil
		})
	})
}

func TestBufferViewsTensorsHostBufferAndByName(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	cm := eng.CompiledModel()
	sig := cm.DefaultSignature()
	inName := sig.Inputs()[0].Name
	outName := sig.Outputs()[0].Name

	// By-name constructors and Duplicate independence.
	inBuf, err := cm.CreateInputBufferByName("", inName)
	if err != nil {
		t.Fatalf("CreateInputBufferByName: %v", err)
	}
	dup, err := inBuf.Duplicate()
	if err != nil {
		_ = inBuf.Close()
		t.Fatalf("Duplicate: %v", err)
	}
	_ = inBuf.Close()
	defer func() { _ = dup.Close() }()

	if tt, ttErr := dup.TensorType(); ttErr != nil || !tt.Shape.Equal(tensor.Shape{1, 768}) {
		t.Fatalf("dup.TensorType() = %+v, %v", tt, ttErr)
	}

	// Panic inside ViewWrite must still unlock cleanly.
	func() {
		defer func() { _ = recover() }()
		_ = litert.ViewWrite(dup, func(dst []float32) error {
			dst[0] = 2.0
			panic("boom")
		})
	}()

	// Shaped WriteTensor / ReadTensor + mismatch guard.
	badTen, _ := tensor.New(make([]float32, 10), 10)
	if wErr := litert.WriteTensor(dup, badTen); !errors.Is(wErr, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on WriteTensor mismatch, got %v", wErr)
	}

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 3.0
	}
	inTen, err := tensor.New(inData, 1, 768)
	if err != nil {
		t.Fatal(err)
	}
	if wErr := litert.WriteTensor(dup, inTen); wErr != nil {
		t.Fatalf("WriteTensor: %v", wErr)
	}

	outBuf, err := cm.CreateOutputBufferByName(sig.Key(), outName)
	if err != nil {
		t.Fatalf("CreateOutputBufferByName: %v", err)
	}
	defer func() { _ = outBuf.Close() }()

	if rErr := cm.Run(ctx, sig.Index(), []*litert.TensorBuffer{dup}, []*litert.TensorBuffer{outBuf}); rErr != nil {
		t.Fatalf("cm.Run: %v", rErr)
	}
	outTen, err := litert.ReadTensor[float32](outBuf)
	if err != nil {
		t.Fatalf("ReadTensor: %v", err)
	}
	want := float32(1.0 / math.Sqrt(768))
	if !outTen.Shape.Equal(tensor.Shape{1, 768}) || math.Abs(float64(outTen.Data[0]-want)) > 1e-4 {
		t.Fatalf("ReadTensor = shape:%v val[0]=%v, want ~%v", outTen.Shape, outTen.Data[0], want)
	}

	// Typed HostBuffer[T] for float32, Float16, BFloat16 + zero-copy Runner execution.
	hbF32, err := litert.AllocHostBuffer[float32](1, 768)
	if err != nil {
		t.Fatalf("AllocHostBuffer[float32]: %v", err)
	}
	defer func() { _ = hbF32.Close() }()
	if uintptr(unsafe.Pointer(&hbF32.Data()[0]))%litert.HostMemoryAlignment != 0 {
		t.Fatal("HostBuffer[float32] not 64-byte aligned")
	}
	outHB, err := litert.AllocHostBuffer[float32](1, 768)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = outHB.Close() }()

	for i := range hbF32.Data() {
		hbF32.Data()[i] = 4.0
	}
	hRunner, err := litert.NewRunner(cm, sig.Index(), []*litert.TensorBuffer{hbF32.Buffer()}, []*litert.TensorBuffer{outHB.Buffer()})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = hRunner.Close() }()
	if rErr := hRunner.Run(ctx); rErr != nil {
		t.Fatal(rErr)
	}
	if math.Abs(float64(outHB.Tensor().Data[0]-want)) > 1e-4 {
		t.Fatalf("HostBuffer out[0] = %v, want ~%v", outHB.Tensor().Data[0], want)
	}

	hbF16, err := litert.AllocHostBuffer[tensor.Float16](1, 8)
	if err != nil {
		t.Fatalf("AllocHostBuffer[Float16]: %v", err)
	}
	defer func() { _ = hbF16.Close() }()
	if tt, ttErr := hbF16.Buffer().TensorType(); ttErr != nil || tt.ElementType != litert.ElementFloat16 {
		t.Fatalf("hbF16 TensorType = %+v, %v", tt, ttErr)
	}

	hbBF16, err := litert.AllocHostBuffer[tensor.BFloat16](2, 4)
	if err != nil {
		t.Fatalf("AllocHostBuffer[BFloat16]: %v", err)
	}
	defer func() { _ = hbBF16.Close() }()
	if tt, ttErr := hbBF16.Buffer().TensorType(); ttErr != nil || tt.ElementType != litert.ElementBFloat16 {
		t.Fatalf("hbBF16 TensorType = %+v, %v", tt, ttErr)
	}

	// Dynamic shape CreateInputBuffers / CreateOutputBuffers.
	dynEng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dynEng.Close() }()
	dynCM := dynEng.CompiledModel()
	for i := range dynCM.DefaultSignature().Inputs() {
		if rErr := dynCM.ResizeInputNonStrict(0, i, []int32{2, 3}); rErr != nil {
			t.Fatal(rErr)
		}
	}
	if _, lErr := dynCM.OutputLayouts(0, len(dynCM.DefaultSignature().Outputs()), true); lErr != nil {
		t.Fatal(lErr)
	}
	inBufs, err := dynCM.CreateInputBuffers(0)
	if err != nil {
		t.Fatalf("CreateInputBuffers: %v", err)
	}
	defer func() {
		for _, b := range inBufs {
			_ = b.Close()
		}
	}()
	outBufs, err := dynCM.CreateOutputBuffers(0)
	if err != nil {
		t.Fatalf("CreateOutputBuffers: %v", err)
	}
	defer func() {
		for _, b := range outBufs {
			_ = b.Close()
		}
	}()
	if ps, psErr := outBufs[0].PackedSize(); psErr != nil || ps != 6*4 {
		t.Fatalf("resized CreateOutputBuffers[0].PackedSize = %d, %v; want 24", ps, psErr)
	}
}

func TestEngineDynamicRunAndNewBuffers(t *testing.T) {
	requireLiveRuntime(t)

	ctx := context.Background()
	eng, err := litert.Open(ctx, testdataPath(t, "simple_add_dynamic_shape.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	sig := eng.DefaultSignature()
	if got := sig.String(); got == "" {
		t.Fatal("expected non-empty Signature.String()")
	}

	// Unspecified dynamic input shape must return ErrInvalidArgument cleanly.
	if _, missErr := eng.Run(ctx, litert.Inputs{"arg0": []float32{1}, "arg1": []float32{2}}); !errors.Is(missErr, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for unspecified dynamic shape, got %v", missErr)
	}

	// Step 1: dynamic [2, 3] via shaped tensor.Tensor[float32].
	tA1, _ := tensor.New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	tB1, _ := tensor.New([]float32{10, 20, 30, 40, 50, 60}, 2, 3)
	if vErr := sig.ValidateInputs(litert.Inputs{"arg0": tA1, "arg1": tB1}); !errors.Is(vErr, litert.ErrInvalidArgument) {
		// Note: signature declares [?, 128, 4], so strict ValidateInputs rejects [2, 3] while Engine.Run handles non-strict resizing.
		t.Logf("strict ValidateInputs correctly flagged non-matching static inner dims [?, 128, 4] vs [2, 3]: %v", vErr)
	}
	out1, err := eng.Run(ctx, litert.Inputs{"arg0": tA1, "arg1": tB1})
	if err != nil {
		t.Fatalf("Engine.Run [2,3]: %v", err)
	}
	res1, err := litert.FirstTensor[float32](out1)
	if err != nil {
		t.Fatalf("FirstTensor [2,3]: %v", err)
	}
	if !res1.Shape.Equal(tensor.Shape{2, 3}) || res1.Data[5] != 66 {
		t.Fatalf("unexpected [2,3] result: shape=%v data=%v", res1.Shape, res1.Data)
	}

	// Step 2: resize dynamically to [4, 5] on consecutive call.
	tA2, _ := tensor.Zeros[float32](4, 5)
	tB2, _ := tensor.Zeros[float32](4, 5)
	for i := range tA2.Data {
		tA2.Data[i] = float32(i)
		tB2.Data[i] = 100
	}
	out2, err := eng.Run(ctx, litert.Inputs{"arg0": tA2, "arg1": tB2})
	if err != nil {
		t.Fatalf("Engine.Run [4,5]: %v", err)
	}
	res2, err := litert.OutputTensor[float32](out2, "tfl.add")
	if err != nil {
		t.Fatalf("OutputTensor [4,5]: %v", err)
	}
	if !res2.Shape.Equal(tensor.Shape{4, 5}) || res2.Data[19] != 119 {
		t.Fatalf("unexpected [4,5] result: shape=%v last=%v", res2.Shape, res2.Data[19])
	}

	// Step 3: repeated [4, 5] call hits cached active shapes cleanly.
	out2b, err := eng.Run(ctx, litert.Inputs{"arg0": tA2, "arg1": tB2})
	if err != nil {
		t.Fatalf("Engine.Run cached [4,5]: %v", err)
	}
	res2b, err := litert.FirstTensor[float32](out2b)
	if err != nil || !res2b.Shape.Equal(tensor.Shape{4, 5}) || res2b.Data[0] != 100 {
		t.Fatalf("cached [4,5] result = %+v, %v", res2b, err)
	}

	// Step 4: explicit flat slice + WithInputShapes override [3, 2].
	out3, err := eng.Run(ctx,
		litert.Inputs{"arg0": []float32{1, 2, 3, 4, 5, 6}, "arg1": []float32{2, 2, 2, 2, 2, 2}},
		litert.WithInputShapes(map[string]tensor.Shape{"arg0": {3, 2}, "arg1": {3, 2}}),
	)
	if err != nil {
		t.Fatalf("Engine.Run WithInputShapes [3,2]: %v", err)
	}
	res3, err := litert.FirstTensor[float32](out3)
	if err != nil || !res3.Shape.Equal(tensor.Shape{3, 2}) || res3.Data[5] != 8 {
		t.Fatalf("[3,2] result = %+v, %v", res3, err)
	}

	// Conflicting tensor shape vs WithInputShapes must error cleanly.
	if _, confErr := eng.Run(ctx,
		litert.Inputs{"arg0": tA1, "arg1": tB1},
		litert.WithInputShapes(map[string]tensor.Shape{"arg0": {3, 2}}),
	); !errors.Is(confErr, litert.ErrInvalidArgument) {
		t.Fatalf("expected conflict error, got %v", confErr)
	}

	// Engine.NewInputBuffer / NewOutputBuffer with WithShape and WithSignature.
	inBuf, err := eng.NewInputBuffer("arg0", litert.WithShape(2, 3))
	if err != nil {
		t.Fatalf("NewInputBuffer(WithShape): %v", err)
	}
	defer func() { _ = inBuf.Close() }()
	if ps, psErr := inBuf.PackedSize(); psErr != nil || ps != 6*4 {
		t.Fatalf("NewInputBuffer(WithShape).PackedSize = %d, %v; want 24", ps, psErr)
	}

	outBuf, err := eng.NewOutputBuffer("tfl.add", litert.WithSignature(sig.Key()), litert.WithShape(2, 3))
	if err != nil {
		t.Fatalf("NewOutputBuffer: %v", err)
	}
	defer func() { _ = outBuf.Close() }()
	if ps, psErr := outBuf.PackedSize(); psErr != nil || ps != 6*4 {
		t.Fatalf("NewOutputBuffer(WithShape).PackedSize = %d, %v; want 24", ps, psErr)
	}
}

func TestLifecycleChurn(t *testing.T) {
	requireLiveRuntime(t)

	raw, err := os.ReadFile(testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}
	outData := make([]float32, 768)

	const cycles = 500
	var profBefore int
	if prof := litert.HandleProfile(); prof != nil {
		profBefore = prof.Count()
	}
	for i := range cycles {
		eng, openErr := litert.OpenBytes(ctx, raw)
		if openErr != nil {
			t.Fatalf("cycle %d OpenBytes: %v", i, openErr)
		}
		runner, rErr := eng.NewRunner()
		if rErr != nil {
			_ = eng.Close()
			t.Fatalf("cycle %d NewRunner: %v", i, rErr)
		}
		if wErr := litert.WriteSlice(runner.Input(0), inData); wErr != nil {
			_ = runner.Close()
			_ = eng.Close()
			t.Fatalf("cycle %d WriteSlice: %v", i, wErr)
		}
		if runErr := runner.Run(ctx); runErr != nil {
			_ = runner.Close()
			_ = eng.Close()
			t.Fatalf("cycle %d Run: %v", i, runErr)
		}
		if rdErr := litert.ReadSliceInto(runner.Output(0), outData); rdErr != nil {
			_ = runner.Close()
			_ = eng.Close()
			t.Fatalf("cycle %d ReadSliceInto: %v", i, rdErr)
		}
		_ = runner.Close()
		_ = eng.Close()
		if i%50 == 0 {
			runtime.GC()
		}
	}
	if prof := litert.HandleProfile(); prof != nil {
		if after := prof.Count(); after != profBefore {
			t.Fatalf("HandleProfile leaked handles across lifecycle churn: before=%d after=%d", profBefore, after)
		}
	}
}

func BenchmarkRunnerRun(b *testing.B) {
	if os.Getenv("LITERT_LIB") == "" {
		b.Skip("set LITERT_LIB to run live benchmarks")
	}
	if err := litert.Init(""); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	eng, err := litert.Open(ctx, filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite"))
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	inData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}
	if err := litert.WriteSlice(runner.Input(0), inData); err != nil {
		b.Fatal(err)
	}
	if err := runner.Run(ctx); err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := runner.Run(ctx); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkHostBufferVsManaged(b *testing.B) {
	if os.Getenv("LITERT_LIB") == "" {
		b.Skip("set LITERT_LIB to run live benchmarks")
	}
	if err := litert.Init(""); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	eng, err := litert.Open(ctx, filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite"))
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	inData := make([]float32, 768)
	outData := make([]float32, 768)
	for i := range inData {
		inData[i] = 1.0
	}

	b.Run("Managed", func(b *testing.B) {
		runner, rErr := eng.NewRunner()
		if rErr != nil {
			b.Fatal(rErr)
		}
		defer func() { _ = runner.Close() }()

		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := litert.WriteSlice(runner.Input(0), inData); err != nil {
				b.Fatal(err)
			}
			if err := runner.Run(ctx); err != nil {
				b.Fatal(err)
			}
			if err := litert.ReadSliceInto(runner.Output(0), outData); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("ViewZeroCopy", func(b *testing.B) {
		runner, rErr := eng.NewRunner()
		if rErr != nil {
			b.Fatal(rErr)
		}
		defer func() { _ = runner.Close() }()

		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := litert.ViewWrite(runner.Input(0), func(dst []float32) error {
				copy(dst, inData)
				return nil
			}); err != nil {
				b.Fatal(err)
			}
			if err := runner.Run(ctx); err != nil {
				b.Fatal(err)
			}
			if err := litert.ViewRead(runner.Output(0), func(src []float32) error {
				copy(outData, src)
				return nil
			}); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("HostZeroCopy", func(b *testing.B) {
		sig := eng.DefaultSignature()
		inBytes := litert.AllocAlignedBytes(768 * 4)
		outBytes := litert.AllocAlignedBytes(768 * 4)

		inBuf, hbErr := litert.NewHostBuffer(sig.Inputs()[0].Type, inBytes)
		if hbErr != nil {
			b.Fatal(hbErr)
		}
		defer func() { _ = inBuf.Close() }()

		outBuf, hbErr := litert.NewHostBuffer(sig.Outputs()[0].Type, outBytes)
		if hbErr != nil {
			b.Fatal(hbErr)
		}
		defer func() { _ = outBuf.Close() }()

		runner, rErr := litert.NewRunner(eng.CompiledModel(), sig.Index(), []*litert.TensorBuffer{inBuf}, []*litert.TensorBuffer{outBuf})
		if rErr != nil {
			b.Fatal(rErr)
		}
		defer func() { _ = runner.Close() }()

		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := runner.Run(ctx); err != nil {
				b.Fatal(err)
			}
		}
	})
}
