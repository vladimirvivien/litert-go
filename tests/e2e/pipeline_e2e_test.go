package e2e_test

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"math"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

type countingScaler struct {
	calls atomic.Int32
}

func (s *countingScaler) Scale(dst *image.RGBA, src image.Image) {
	s.calls.Add(1)
	draw.Draw(dst, dst.Bounds(), src, src.Bounds().Min, draw.Src)
}

func TestE2EPipelineImageAndScoresOptions(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	clsPath := downloadModel(t, modelImageClassifier)
	embPath := downloadModel(t, modelImageEmbedder)
	ctx := t.Context()

	clsEng, err := litert.Open(ctx, clsPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open classifier: %v", err)
	}
	defer func() { _ = clsEng.Close() }()

	clsRunner, err := clsEng.NewRunner()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = clsRunner.Close() }()

	inName := clsEng.DefaultSignature().Inputs()[0].Name
	outName := clsEng.DefaultSignature().Outputs()[0].Name
	img := makePatternRGBA(300, 200, "checker")

	// Reject explicit MeanStd on quantized uint8 classifier.
	if _, mErr := pipeline.New(clsRunner,
		pipeline.Image(pipeline.MeanStd([3]float32{127.5, 127.5, 127.5}, [3]float32{127.5, 127.5, 127.5})),
		pipeline.Scores(),
	); !errors.Is(mErr, litert.ErrInvalidArgument) {
		t.Fatalf("MeanStd on uint8 classifier: expected ErrInvalidArgument, got %v", mErr)
	}

	// Exercise ResizeStretch, ResizeCenterCrop, ResizeLetterbox+PadColor, Interpolation, ChannelOrder,
	// custom Scaler, TensorName/TensorIndex, ScoreAuto/ScoreSoftmax/ScoreRaw, MinScore, Labels+LabelsFile("").
	scaler := &countingScaler{}
	pCustomScaler, err := pipeline.New(clsRunner,
		pipeline.Image(
			pipeline.TensorName(inName),
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
			pipeline.Interpolation(vision.InterpNearest),
			pipeline.ChannelOrder(vision.OrderBGR),
			pipeline.Scaler(scaler),
		),
		pipeline.Scores(
			pipeline.TensorName(outName),
			pipeline.TopK(3),
			pipeline.ScoreSoftmax,
			pipeline.MinScore(0.0),
			pipeline.Labels([]string{"lbl0", "lbl1"}),
			pipeline.LabelsFile(""), // empty path must NOT wipe explicit Labels above
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(custom scaler + Scores): %v", err)
	}
	if !strings.Contains(pCustomScaler.Describe(), "BGR") || !strings.Contains(pCustomScaler.Describe(), "mode=softmax") {
		t.Fatalf("unexpected Describe(): %q", pCustomScaler.Describe())
	}
	preds, err := pCustomScaler.Run(ctx, img)
	if err != nil {
		t.Fatalf("pCustomScaler.Run: %v", err)
	}
	if scaler.calls.Load() != 1 || len(preds) != 3 {
		t.Fatalf("scaler calls=%d preds=%d, want 1 and 3", scaler.calls.Load(), len(preds))
	}

	// Exercise ScoreRaw + MinScore filtering with TensorIndex.
	pRaw, err := pipeline.New(clsRunner,
		pipeline.Image(pipeline.TensorIndex(0), pipeline.Resize(vision.ResizeStretch)),
		pipeline.Scores(pipeline.TensorIndex(0), pipeline.ScoreRaw, pipeline.TopK(5), pipeline.MinScore(0.999999)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(ScoreRaw): %v", err)
	}
	rawPreds, err := pRaw.Run(ctx, img)
	if err != nil {
		t.Fatalf("pRaw.Run: %v", err)
	}
	for _, p := range rawPreds {
		if p.Score < 0.999999 {
			t.Fatalf("MinScore failed to filter %+v", p)
		}
	}

	// Exercise explicit MeanStd on float32 image embedder model + raw vs L2-normalized Embedding.
	embEng, err := litert.Open(ctx, embPath,
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open embedder: %v", err)
	}
	defer func() { _ = embEng.Close() }()

	pEmbNorm, err := pipeline.New(embEng,
		pipeline.Image(
			pipeline.Resize(vision.ResizeCenterCrop),
			pipeline.MeanStd([3]float32{127.5, 127.5, 127.5}, [3]float32{127.5, 127.5, 127.5}),
		),
		pipeline.Embedding(pipeline.TensorIndex(0), pipeline.L2Normalize()),
	)
	if err != nil {
		t.Fatalf("pipeline.New(MeanStd + Embedding): %v", err)
	}
	if !strings.Contains(pEmbNorm.Describe(), "norm=explicit") || !strings.Contains(pEmbNorm.Describe(), "l2norm") {
		t.Fatalf("unexpected embedder Describe(): %q", pEmbNorm.Describe())
	}
	vec, err := pEmbNorm.Run(ctx, img)
	if err != nil || len(vec) == 0 {
		t.Fatalf("embedder Run: len=%d err=%v", len(vec), err)
	}
	var sumSq float64
	for _, x := range vec {
		sumSq += float64(x) * float64(x)
	}
	if math.Abs(math.Sqrt(sumSq)-1.0) > 1e-4 {
		t.Fatalf("expected unit norm embedding, got %v", math.Sqrt(sumSq))
	}
}

func TestE2EPipelineSSDOptionsAndMultiStageComposition(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	detPath := downloadModel(t, modelObjectDetector)
	clsPath := downloadModel(t, modelImageClassifier)
	embPath := downloadModel(t, modelImageEmbedder)
	ctx := t.Context()

	detEng, err := litert.Open(ctx, detPath,
		litert.WithLibDir(libDir),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = detEng.Close() }()

	detRunner, err := detEng.NewRunner()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = detRunner.Close() }()

	frame := makePatternRGBA(640, 360, "checker")

	// Exercise SSD with ClassAgnosticNMS, NoNMS, explicit OutputIndices, and Labels+LabelsFile("").
	pNoNMS, err := pipeline.New(detRunner,
		pipeline.Image(pipeline.Resize(vision.ResizeLetterbox)),
		pipeline.SSD(
			pipeline.Threshold(0.01),
			pipeline.NoNMS(),
			pipeline.OutputIndices(0, 1, 2, 3),
			pipeline.Labels([]string{"obj0", "obj1"}),
			pipeline.LabelsFile(""),
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(SSD NoNMS): %v", err)
	}
	detsNoNMS, err := pNoNMS.Run(ctx, frame)
	if err != nil {
		t.Fatalf("SSD NoNMS Run: %v", err)
	}

	pAgnostic, err := pipeline.New(detRunner,
		pipeline.Image(pipeline.Resize(vision.ResizeLetterbox)),
		pipeline.SSD(
			pipeline.Threshold(0.01),
			pipeline.ClassAgnosticNMS(0.3),
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(SSD ClassAgnosticNMS): %v", err)
	}
	detsAg, err := pAgnostic.Run(ctx, frame)
	if err != nil {
		t.Fatalf("SSD ClassAgnosticNMS Run: %v", err)
	}
	if len(detsAg) > len(detsNoNMS) {
		t.Fatalf("ClassAgnosticNMS returned more boxes (%d) than NoNMS (%d)", len(detsAg), len(detsNoNMS))
	}

	// Imperative multi-stage composition: Detect -> CropBox -> Classify -> Embed.
	clsEng, err := litert.Open(ctx, clsPath, litert.WithLibDir(libDir), litert.WithLogSeverity(litert.LogWarning))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = clsEng.Close() }()

	embEng, err := litert.Open(ctx, embPath, litert.WithLibDir(libDir), litert.WithLogSeverity(litert.LogWarning))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = embEng.Close() }()

	classifyCrop, err := pipeline.New(clsEng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(3)),
	)
	if err != nil {
		t.Fatal(err)
	}
	embedCrop, err := pipeline.New(embEng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Embedding(pipeline.L2Normalize()),
	)
	if err != nil {
		t.Fatal(err)
	}

	var crop image.Image
	if len(detsAg) > 0 {
		crop = vision.CropBox(frame, detsAg[0].Box)
	}
	if crop == nil {
		crop = vision.CropBox(frame, tensor.Box{YMin: 0.1, XMin: 0.1, YMax: 0.9, XMax: 0.9})
	}
	if crop == nil {
		t.Fatal("vision.CropBox returned nil for valid region")
	}

	clsPreds, err := classifyCrop.Run(ctx, crop)
	if err != nil || len(clsPreds) != 3 {
		t.Fatalf("stage-2 classifyCrop = %+v, %v", clsPreds, err)
	}
	embVec, err := embedCrop.Run(ctx, crop)
	if err != nil || len(embVec) == 0 {
		t.Fatalf("stage-3 embedCrop = len %d, %v", len(embVec), err)
	}
}

func TestE2EPipelineAudioOptionsAndSamples(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	yamnetPath := downloadModel(t, modelAudioYAMNet)
	ctx := t.Context()

	eng, err := litert.Open(ctx, yamnetPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	inName := eng.DefaultSignature().Inputs()[0].Name

	// Synthesize 1s mono 16 kHz sine wave.
	samples16k := make([]float32, 16000)
	for i := range samples16k {
		samples16k[i] = float32(0.5 * math.Sin(2.0*math.Pi*440.0*float64(i)/16000.0))
	}

	// AudioSamples(SampleRate) without mel must reject cleanly.
	if _, sErr := pipeline.New(eng,
		pipeline.AudioSamples(pipeline.SampleRate(16000)),
		pipeline.Scores(),
	); !errors.Is(sErr, litert.ErrInvalidArgument) {
		t.Fatalf("AudioSamples(SampleRate) without mel: expected ErrInvalidArgument, got %v", sErr)
	}

	pPCM, err := pipeline.New(eng,
		pipeline.Audio(pipeline.SampleRate(16000), pipeline.TensorName(inName)),
		pipeline.Scores(pipeline.TopK(3)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(Audio): %v", err)
	}
	pSamples, err := pipeline.New(eng,
		pipeline.AudioSamples(pipeline.TensorIndex(0)),
		pipeline.Scores(pipeline.TopK(3)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(AudioSamples): %v", err)
	}

	predsPCM, err := pPCM.Run(ctx, audio.PCM{Samples: samples16k, SampleRate: 16000, Channels: 1})
	if err != nil || len(predsPCM) != 3 {
		t.Fatalf("Audio Run = %+v, %v", predsPCM, err)
	}
	predsSamples, err := pSamples.Run(ctx, samples16k)
	if err != nil || len(predsSamples) != 3 {
		t.Fatalf("AudioSamples Run = %+v, %v", predsSamples, err)
	}
	if predsPCM[0].Index != predsSamples[0].Index || predsPCM[0].Label != predsSamples[0].Label {
		t.Fatalf("Audio vs AudioSamples top-1 mismatch: %+v vs %+v", predsPCM[0], predsSamples[0])
	}
}

func TestE2EPipelineSignaturesErrorsAndCancellation(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()

	eng, err := litert.Open(ctx, testdataFixture(t, "reverse_signature_model.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	sigs := eng.Signatures()
	if len(sigs) == 0 {
		t.Fatal("expected named signatures")
	}
	sig := sigs[0]
	inElems, ok := sig.Inputs()[0].Type.NumElements()
	if !ok || inElems <= 0 {
		inElems = 1
	}

	type xy struct{ x, y []float32 }
	customIn := pipeline.Input(func(bufs *pipeline.InputBuffers, in xy) error {
		if bufs.NumBuffers() != 2 {
			return errors.New("expected 2 input buffers")
		}
		bufs.SetLetterbox(vision.LetterboxInfo{SrcWidth: 100, SrcHeight: 50, DstWidth: 50, DstHeight: 50, Scale: 0.5})
		if wErr := bufs.BufferByName("x").WriteSlice(in.x); wErr != nil {
			return wErr
		}
		return bufs.BufferByName("y").WriteSlice(in.y)
	})
	type sumLB struct {
		sum []float32
		lb  vision.LetterboxInfo
	}
	customOut := pipeline.Output(func(res *pipeline.Result) (sumLB, error) {
		if res.NumBuffers() != 2 {
			return sumLB{}, errors.New("expected 2 output buffers")
		}
		sum, sErr := res.BufferByName("sum").ReadSlice[float32]()
		if sErr != nil {
			return sumLB{}, sErr
		}
		lb, hasLB := res.Letterbox()
		if !hasLB {
			return sumLB{}, errors.New("missing letterbox metadata")
		}
		return sumLB{sum: sum, lb: lb}, nil
	})

	// Test WithSignatureIndex + custom SetLetterbox/Letterbox round-trip across RunnerPool.
	pool, err := eng.NewRunnerPool(2, litert.WithSignature(sig.Key()))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = pool.Close() }()

	pSig, err := pipeline.New(pool, customIn, customOut, pipeline.WithSignatureIndex(sig.Index()))
	if err != nil {
		t.Fatalf("pipeline.New(pool, WithSignatureIndex): %v", err)
	}
	x := make([]float32, inElems)
	y := make([]float32, inElems)
	for i := range inElems {
		x[i] = 2.0
		y[i] = 5.0
	}
	res, err := pSig.Run(ctx, xy{x: x, y: y})
	if err != nil || len(res.sum) != inElems || res.sum[0] != 7.0 || res.lb.Scale != 0.5 {
		t.Fatalf("custom signature pipeline = %+v, %v", res, err)
	}

	// Error contracts: unknown tensor, canceled context, closed executor.
	if _, tErr := pipeline.New(eng, pipeline.Vector[float32](pipeline.TensorName("does_not_exist")), pipeline.Embedding()); !errors.Is(tErr, litert.ErrNotFound) {
		t.Fatalf("unknown tensor name: expected ErrNotFound, got %v", tErr)
	}

	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	if _, cErr := pSig.Run(canceledCtx, xy{x: x, y: y}); !errors.Is(cErr, context.Canceled) {
		t.Fatalf("canceled pipeline.Run: expected context.Canceled, got %v", cErr)
	}

	tmpEng, err := litert.Open(ctx, testdataFixture(t, "simple_l2_norm.tflite"), litert.WithLibDir(libDir))
	if err != nil {
		t.Fatal(err)
	}
	_ = tmpEng.Close()
	if _, clErr := pipeline.New(tmpEng, pipeline.Vector[float32](), pipeline.Embedding()); !errors.Is(clErr, litert.ErrClosed) {
		t.Fatalf("closed Engine pipeline.New: expected ErrClosed, got %v", clErr)
	}
}
