package pipeline_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
)

func requireLiveRuntime(t *testing.T) string {
	t.Helper()
	lib := os.Getenv("LITERT_LIB")
	if lib == "" {
		t.Skip("set LITERT_LIB to run live LiteRT pipeline integration tests")
	}
	return lib
}

func testdataPath(t *testing.T, name string) string {
	t.Helper()
	return filepath.Join("..", "..", "testdata", name)
}

func TestLivePipelineExecutors(t *testing.T) {
	libDir := requireLiveRuntime(t)
	ctx := context.Background()

	eng, err := litert.Open(ctx, testdataPath(t, "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	inVec := make([]float32, 768)
	for i := range inVec {
		inVec[i] = 2.0
	}
	want := float32(1.0 / math.Sqrt(768))

	// 1. Engine executor.
	pEng, err := pipeline.New(eng, pipeline.Vector[float32](), pipeline.Embedding(pipeline.L2Normalize()))
	if err != nil {
		t.Fatal(err)
	}
	outEng, err := pEng.Run(ctx, inVec)
	if err != nil || len(outEng) != 768 || math.Abs(float64(outEng[0]-want)) > 1e-4 {
		t.Fatalf("Engine pipeline output[0]=%v len=%d err=%v (want ~%v)", outEng[0], len(outEng), err, want)
	}

	// 2. Reusable Runner executor.
	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	pRun, err := pipeline.New(runner, pipeline.Vector[float32](), pipeline.Embedding())
	if err != nil {
		t.Fatal(err)
	}
	outRun, err := pRun.Run(ctx, inVec)
	if err != nil || len(outRun) != 768 || math.Abs(float64(outRun[0]-want)) > 1e-4 {
		t.Fatalf("Runner pipeline output[0]=%v len=%d err=%v", outRun[0], len(outRun), err)
	}

	// 3. Concurrent RunnerPool executor under -race.
	pool, err := eng.NewRunnerPool(3)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = pool.Close() }()

	pPool, err := pipeline.New(pool, pipeline.Vector[float32](), pipeline.Embedding(pipeline.L2Normalize()))
	if err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	for g := range 6 {
		wg.Go(func() {
			localIn := make([]float32, 768)
			for i := range localIn {
				localIn[i] = float32(g + 1)
			}
			for iter := range 10 {
				got, rErr := pPool.Run(ctx, localIn)
				if rErr != nil || len(got) != 768 || math.Abs(float64(got[0]-want)) > 1e-4 {
					t.Errorf("pool worker %d iter %d: len=%d err=%v", g, iter, len(got), rErr)
					return
				}
			}
		})
	}
	wg.Wait()
}

func TestLivePipelineSignatureAndCustom(t *testing.T) {
	libDir := requireLiveRuntime(t)
	ctx := context.Background()

	eng, err := litert.Open(ctx, testdataPath(t, "reverse_signature_model.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	sigs := eng.Signatures()
	if len(sigs) == 0 {
		t.Skip("fixture has no named signatures")
	}
	sigKey := sigs[0].Key()

	type pairIn struct {
		x, y []float32
	}
	type pairOut struct {
		sum, prod []float32
	}

	pCustom, err := pipeline.New(eng,
		pipeline.Input(func(bufs *pipeline.InputBuffers, in pairIn) error {
			if wErr := bufs.BufferByName("x").WriteSlice(in.x); wErr != nil {
				return wErr
			}
			return bufs.BufferByName("y").WriteSlice(in.y)
		}),
		pipeline.Output(func(res *pipeline.Result) (pairOut, error) {
			sum, sErr := res.BufferByName("sum").ReadSlice[float32]()
			if sErr != nil {
				return pairOut{}, sErr
			}
			prod, pErr := res.BufferByName("prod").ReadSlice[float32]()
			if pErr != nil {
				return pairOut{}, pErr
			}
			return pairOut{sum: sum, prod: prod}, nil
		}),
		pipeline.WithSignature(sigKey),
	)
	if err != nil {
		t.Fatal(err)
	}

	inElems, ok := sigs[0].Inputs()[0].Type.NumElements()
	if !ok || inElems <= 0 {
		inElems = 1
	}
	x := make([]float32, inElems)
	y := make([]float32, inElems)
	for i := range x {
		x[i] = 3.0
		y[i] = 5.0
	}

	got, err := pCustom.Run(ctx, pairIn{x: x, y: y})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.sum) != inElems || got.sum[0] != 8.0 || got.prod[0] != 15.0 {
		t.Fatalf("unexpected reverse_signature_model output: sum=%v prod=%v", got.sum, got.prod)
	}
}

func BenchmarkPipelineRunner(b *testing.B) {
	libDir := os.Getenv("LITERT_LIB")
	if libDir == "" {
		b.Skip("set LITERT_LIB to run live pipeline benchmarks")
	}
	ctx := context.Background()
	eng, err := litert.Open(ctx, filepath.Join("..", "..", "testdata", "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	runner, err := eng.NewRunner()
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	p, err := pipeline.New(runner, pipeline.Vector[float32](), pipeline.Embedding(pipeline.L2Normalize()))
	if err != nil {
		b.Fatal(err)
	}
	inVec := make([]float32, 768)
	for i := range inVec {
		inVec[i] = 1.0
	}

	b.ReportAllocs()
	for b.Loop() {
		out, rErr := p.Run(ctx, inVec)
		if rErr != nil || len(out) != 768 {
			b.Fatalf("Run failed: len=%d err=%v", len(out), rErr)
		}
	}
}
