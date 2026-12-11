package e2e_test

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/pipeline"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

func TestE2EDownloadedImageClassification(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	modelPath := downloadModel(t, modelImageClassifier)
	ctx := t.Context()

	// Verify standalone metadata / associated-file inspection before opening Engine.
	assocFiles, err := litert.ReadAssociatedFiles(modelPath)
	if err != nil || len(assocFiles) == 0 {
		t.Fatalf("ReadAssociatedFiles(%q) = len %d, %v", modelPath, len(assocFiles), err)
	}

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open classifier: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	meta, err := eng.ParsedMetadata()
	if err != nil || meta == nil {
		t.Fatalf("ParsedMetadata: %v", err)
	}
	labels, err := eng.Labels()
	if err != nil || len(labels) < 1000 {
		t.Fatalf("Engine.Labels() = len %d, %v; want >= 1000", len(labels), err)
	}
	modelLabels, err := eng.Model().Labels()
	if err != nil || len(modelLabels) != len(labels) {
		t.Fatalf("Model.Labels() = len %d, %v; want %d", len(modelLabels), err, len(labels))
	}

	// Encode a synthetic image as PNG bytes and decode via vision.DecodeBytes.
	pngBytes := encodePatternPNG(t, 320, 240, "checker")
	img, err := vision.DecodeBytes(pngBytes)
	if err != nil {
		t.Fatalf("vision.DecodeBytes: %v", err)
	}

	// 1. Engine-backed pipeline using embedded TFLITE_METADATA labels.
	pEng, err := pipeline.New(eng,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(5)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(eng): %v", err)
	}
	if !strings.Contains(pEng.Describe(), "labels=metadata") {
		t.Fatalf("expected metadata labels in Describe(), got %q", pEng.Describe())
	}
	engPreds, err := pEng.Run(ctx, img)
	if err != nil {
		t.Fatalf("pEng.Run: %v", err)
	}
	if len(engPreds) != 5 {
		t.Fatalf("got %d predictions, want 5", len(engPreds))
	}
	if strings.HasPrefix(engPreds[0].Label, "class_") {
		t.Fatalf("expected resolved metadata label, got fallback %q", engPreds[0].Label)
	}
	if math.IsNaN(float64(engPreds[0].Score)) || engPreds[0].Score <= 0 || engPreds[0].Score > 1.001 {
		t.Fatalf("unexpected top-1 probability: %+v", engPreds[0])
	}

	// 2. Reusable Runner-backed pipeline must produce identical top-1.
	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	pRun, err := pipeline.New(runner,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(5)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(runner): %v", err)
	}
	runPreds, err := pRun.Run(ctx, img)
	if err != nil {
		t.Fatalf("pRun.Run: %v", err)
	}
	if len(runPreds) != 5 || runPreds[0].Index != engPreds[0].Index || runPreds[0].Label != engPreds[0].Label {
		t.Fatalf("runner mismatch: got %+v vs engine %+v", runPreds[0], engPreds[0])
	}

	// 3. Concurrent RunnerPool-backed pipeline under -race.
	pool, err := eng.NewRunnerPool(2,
		litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2})),
	)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	pPool, err := pipeline.New(pool,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(5)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(pool): %v", err)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 3 {
				got, rErr := pPool.Run(ctx, img)
				if rErr != nil || len(got) != 5 || got[0].Index != engPreds[0].Index {
					t.Errorf("concurrent pool classification mismatch: %+v err=%v", got, rErr)
					return
				}
			}
		})
	}
	wg.Wait()

	// 4. Verify ephemeral LabelsFile override (cleaned up via t.TempDir).
	customLabels := make([]string, len(labels))
	for i := range customLabels {
		customLabels[i] = "custom_lbl"
	}
	labelFile := filepath.Join(t.TempDir(), "custom_labels.txt")
	if wErr := os.WriteFile(labelFile, []byte(strings.Join(customLabels, "\n")+"\n"), 0o600); wErr != nil {
		t.Fatal(wErr)
	}
	pOverride, err := pipeline.New(runner,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Scores(pipeline.TopK(1), pipeline.LabelsFile(labelFile)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(LabelsFile): %v", err)
	}
	ovPreds, err := pOverride.Run(ctx, img)
	if err != nil || len(ovPreds) != 1 || ovPreds[0].Label != "custom_lbl" {
		t.Fatalf("LabelsFile override = %+v, %v", ovPreds, err)
	}
}

func TestE2EDownloadedObjectDetectionSSD(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	modelPath := downloadModel(t, modelObjectDetector)
	ctx := t.Context()

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open SSD model: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	meta, err := eng.ParsedMetadata()
	if err != nil || meta == nil {
		t.Fatalf("SSD ParsedMetadata: %v", err)
	}
	hasBBoxMeta := false
	for _, out := range meta.Outputs {
		if out.Content != nil && out.Content.Type == litert.ContentBoundingBox && out.Content.BoundingBox != nil {
			hasBBoxMeta = true
		}
	}
	if !hasBBoxMeta {
		t.Fatalf("expected ContentBoundingBox metadata on %s", modelObjectDetector.name)
	}

	// Verify CompiledModel enriched TFLite_Detection_PostProcess placeholder output shapes
	// so Engine-backed SSD pipelines bind directly without OutputIndices.
	engOuts := eng.DefaultSignature().Outputs()
	if len(engOuts) < 4 || len(engOuts[0].Type.Shape) < 2 || engOuts[0].Type.Shape[len(engOuts[0].Type.Shape)-1] != 4 {
		t.Fatalf("expected enriched SSD boxes shape [..., 4] on Engine signature, got %+v", engOuts)
	}
	engDetectPipe, err := pipeline.New(eng,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.Interpolation(vision.InterpBilinear),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(0.05),
			pipeline.NMS(0.5),
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(eng, SSD): %v", err)
	}

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	detectPipe, err := pipeline.New(runner,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.Interpolation(vision.InterpBilinear),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(0.05),
			pipeline.NMS(0.5),
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(SSD): %v", err)
	}
	if !strings.Contains(detectPipe.Describe(), "labels=metadata") {
		t.Fatalf("expected SSD metadata labels in Describe(), got %q", detectPipe.Describe())
	}

	// Test raw RGB24 frame adapter (vision.FromRGB).
	const w, h = 640, 360
	rawRGB := make([]byte, w*h*3)
	for y := range h {
		for x := range w {
			off := (y*w + x) * 3
			rawRGB[off] = byte((x * 255) / w)
			rawRGB[off+1] = byte((y * 255) / h)
			rawRGB[off+2] = 96
		}
	}
	rgbImg, err := vision.FromRGB(rawRGB, w, h, 0)
	if err != nil {
		t.Fatalf("vision.FromRGB: %v", err)
	}
	dets, err := detectPipe.Run(ctx, rgbImg)
	if err != nil {
		t.Fatalf("SSD Run(FromRGB): %v", err)
	}
	engDets, err := engDetectPipe.Run(ctx, rgbImg)
	if err != nil {
		t.Fatalf("Engine SSD Run(FromRGB): %v", err)
	}
	if len(engDets) != len(dets) {
		t.Fatalf("Engine vs Runner SSD detection count mismatch: %d vs %d", len(engDets), len(dets))
	}
	for _, d := range dets {
		if d.Box.XMin < 0 || d.Box.YMin < 0 || d.Box.XMax > 1 || d.Box.YMax > 1 {
			t.Fatalf("unletterboxed box out of [0,1]: %+v", d.Box)
		}
		if d.Label == "" {
			t.Fatalf("empty detection label: %+v", d)
		}
		_ = vision.CropBox(rgbImg, d.Box)
	}

	// Test planar YCbCr420 camera adapter (vision.FromYCbCr420) + custom Output with Result.Letterbox().
	yPlane := make([]byte, w*h)
	cbPlane := make([]byte, (w/2)*(h/2))
	crPlane := make([]byte, (w/2)*(h/2))
	for i := range yPlane {
		yPlane[i] = 140
	}
	for i := range cbPlane {
		cbPlane[i] = 128
		crPlane[i] = 128
	}
	yuvImg, err := vision.FromYCbCr420(yPlane, cbPlane, crPlane, w, h, 0, 0)
	if err != nil {
		t.Fatalf("vision.FromYCbCr420: %v", err)
	}

	type customOut struct {
		numBoxes int
		lb       vision.LetterboxInfo
	}
	pCustom, err := pipeline.New(runner,
		pipeline.Image(pipeline.Resize(vision.ResizeLetterbox)),
		pipeline.Output(func(res *pipeline.Result) (customOut, error) {
			boxes, bErr := res.Buffer(0).ReadSlice[float32]()
			if bErr != nil {
				return customOut{}, bErr
			}
			lb, ok := res.Letterbox()
			if !ok {
				return customOut{}, os.ErrInvalid
			}
			return customOut{numBoxes: len(boxes) / 4, lb: lb}, nil
		}),
	)
	if err != nil {
		t.Fatalf("pipeline.New(custom Output): %v", err)
	}
	co, err := pCustom.Run(ctx, yuvImg)
	if err != nil {
		t.Fatalf("custom SSD pipeline Run(YCbCr420): %v", err)
	}
	if co.numBoxes == 0 || co.lb.SrcWidth != w || co.lb.SrcHeight != h {
		t.Fatalf("unexpected custom SSD output: %+v", co)
	}
}

func TestE2EDownloadedMediaPipeTwoOutputSSD(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	modelPath := downloadModel(t, modelMediaPipeObjectDetector)
	ctx := t.Context()

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open MediaPipe SSD model: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	meta, err := eng.ParsedMetadata()
	if err != nil || meta == nil {
		t.Fatalf("MediaPipe SSD ParsedMetadata: %v", err)
	}
	if meta.Detector == nil || meta.Detector.Decoding == nil || len(meta.Detector.Anchors) != 19206 {
		t.Fatalf("expected 19206 DETECTOR_METADATA anchors, got %+v", meta.Detector)
	}
	if meta.Detector.Decoding.NumBoxes != 19206 || meta.Detector.Decoding.NumClasses != 90 || meta.Detector.Decoding.NumCoords != 4 {
		t.Fatalf("unexpected DETECTOR_METADATA decoding options: %+v", meta.Detector.Decoding)
	}

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	detectPipe, err := pipeline.New(runner,
		pipeline.Image(
			pipeline.Resize(vision.ResizeLetterbox),
			pipeline.Interpolation(vision.InterpBilinear),
			pipeline.PadColor(color.RGBA{R: 114, G: 114, B: 114, A: 255}),
		),
		pipeline.SSD(
			pipeline.Threshold(0.05),
			pipeline.NMS(0.5),
		),
	)
	if err != nil {
		t.Fatalf("pipeline.New(MediaPipe 2-output SSD): %v", err)
	}
	desc := detectPipe.Describe()
	if !strings.Contains(desc, "anchors=19206") || !strings.Contains(desc, "labels=metadata") {
		t.Fatalf("unexpected MediaPipe SSD Describe(): %q", desc)
	}

	img, err := vision.DecodeBytes(encodePatternPNG(t, 640, 360, "gradient"))
	if err != nil {
		t.Fatalf("DecodeBytes: %v", err)
	}
	dets, err := detectPipe.Run(ctx, img)
	if err != nil {
		t.Fatalf("MediaPipe SSD Run: %v", err)
	}
	for _, d := range dets {
		if d.Box.XMin < 0 || d.Box.YMin < 0 || d.Box.XMax > 1 || d.Box.YMax > 1 {
			t.Fatalf("unletterboxed box out of [0,1]: %+v", d.Box)
		}
		if d.Label == "" || strings.HasPrefix(d.Label, "class_") {
			t.Fatalf("expected embedded COCO label, got %q", d.Label)
		}
	}
}

func TestE2EDownloadedAudioYAMNet(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	modelPath := downloadModel(t, modelAudioYAMNet)
	ctx := t.Context()

	// Synthesize a 1-second 440 Hz stereo 16-bit WAV at 44.1 kHz and test DecodeWAVBytes + DecodeWAV.
	const srcRate = 44100
	var pcmBuf bytes.Buffer
	for i := range srcRate {
		sample := int16(14000 * math.Sin(2.0*math.Pi*440.0*float64(i)/float64(srcRate)))
		_ = binary.Write(&pcmBuf, binary.LittleEndian, sample)
		_ = binary.Write(&pcmBuf, binary.LittleEndian, sample)
	}
	wavBytes := buildStereoWAV16(srcRate, pcmBuf.Bytes())

	pcm, err := audio.DecodeWAVBytes(wavBytes)
	if err != nil {
		t.Fatalf("DecodeWAVBytes: %v", err)
	}
	pcmStream, err := audio.DecodeWAV(bytes.NewReader(wavBytes))
	if err != nil || len(pcmStream.Samples) != len(pcm.Samples) {
		t.Fatalf("DecodeWAV mismatch: len=%d err=%v", len(pcmStream.Samples), err)
	}

	// Exercise MelExtractor.NumFrames + zero-alloc ExtractInto on resampled mono PCM.
	mono16k := audio.PreparePCM(pcm, 16000)
	melExt, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
	if err != nil {
		t.Fatalf("NewMelExtractor: %v", err)
	}
	frames := melExt.NumFrames(len(mono16k))
	if frames <= 0 {
		t.Fatalf("expected positive mel frame count, got %d", frames)
	}
	melDst := make([]float32, frames*melExt.Config().NumMelBins)
	gotFrames, err := melExt.ExtractInto(melDst, mono16k)
	if err != nil || gotFrames != frames {
		t.Fatalf("ExtractInto = %d, %v; want %d", gotFrames, err, frames)
	}

	// Run real YAMNet model on CPU via pipeline.Audio + pipeline.Scores.
	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("Open YAMNet: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	classifyAudio, err := pipeline.New(eng,
		pipeline.Audio(),
		pipeline.Scores(pipeline.TopK(5)),
	)
	if err != nil {
		t.Fatalf("pipeline.New(YAMNet): %v", err)
	}
	preds, err := classifyAudio.Run(ctx, pcm)
	if err != nil {
		t.Fatalf("YAMNet pipeline Run: %v", err)
	}
	if len(preds) != 5 {
		t.Fatalf("expected 5 audio predictions, got %d", len(preds))
	}
	if strings.HasPrefix(preds[0].Label, "class_") {
		t.Fatalf("expected AudioSet label from YAMNet TFLITE_METADATA, got %q", preds[0].Label)
	}
	if math.IsNaN(float64(preds[0].Score)) || preds[0].Score <= 0 {
		t.Fatalf("unexpected YAMNet score: %+v", preds[0])
	}
}

func TestE2EDownloadedImageEmbedder(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	modelPath := downloadModel(t, modelImageEmbedder)
	modelBytes, err := os.ReadFile(modelPath)
	if err != nil {
		t.Fatalf("read downloaded embedder: %v", err)
	}
	ctx := t.Context()

	// Exercise OpenBytes + RunnerPool + pipeline.Embedding(L2Normalize()) concurrently.
	eng, err := litert.OpenBytes(ctx, modelBytes,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("OpenBytes embedder: %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	pool, err := eng.NewRunnerPool(2,
		litert.WithPoolCompileOptions(litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2})),
	)
	if err != nil {
		t.Fatalf("NewRunnerPool: %v", err)
	}
	defer func() { _ = pool.Close() }()

	embedPipe, err := pipeline.New(pool,
		pipeline.Image(pipeline.Resize(vision.ResizeCenterCrop)),
		pipeline.Embedding(pipeline.L2Normalize()),
	)
	if err != nil {
		t.Fatalf("pipeline.New(embedder): %v", err)
	}

	imgA := makePatternRGBA(256, 256, "checker")
	imgB := makePatternRGBA(256, 256, "solid")

	embA, err := embedPipe.Run(ctx, imgA)
	if err != nil {
		t.Fatalf("embedPipe.Run(imgA): %v", err)
	}
	embB, err := embedPipe.Run(ctx, imgB)
	if err != nil {
		t.Fatalf("embedPipe.Run(imgB): %v", err)
	}
	if len(embA) == 0 || len(embA) != len(embB) {
		t.Fatalf("unexpected embedding lengths %d vs %d", len(embA), len(embB))
	}

	// Verify L2 unit norm and cosine similarity separation.
	var normSq float64
	for _, v := range embA {
		normSq += float64(v) * float64(v)
	}
	if math.Abs(math.Sqrt(normSq)-1.0) > 1e-4 {
		t.Fatalf("expected unit L2 norm, got %v", math.Sqrt(normSq))
	}
	selfSim, err := tensor.CosineSimilarity(embA, embA)
	if err != nil || selfSim < 0.999 {
		t.Fatalf("self CosineSimilarity = %v, %v", selfSim, err)
	}
	crossSim, err := tensor.CosineSimilarity(embA, embB)
	if err != nil || crossSim >= 0.999 {
		t.Fatalf("expected distinct images cross similarity < 0.999, got %v (%v)", crossSim, err)
	}

	// Concurrent embedding verification under -race.
	var wg sync.WaitGroup
	for g := range 4 {
		wg.Go(func() {
			src := imgA
			want := embA
			if g%2 == 1 {
				src = imgB
				want = embB
			}
			got, rErr := embedPipe.Run(ctx, src)
			if rErr != nil {
				t.Errorf("concurrent embed worker %d: %v", g, rErr)
				return
			}
			sim, sErr := tensor.CosineSimilarity(got, want)
			if sErr != nil || sim < 0.9999 {
				t.Errorf("concurrent embed drift worker %d: sim=%v err=%v", g, sim, sErr)
			}
		})
	}
	wg.Wait()
}

func TestE2EPipelineDynamicAndCustomStages(t *testing.T) {
	libDir := requireE2ERuntime(t)
	assertNoLeakedHandles(t)

	ctx := t.Context()

	// 1. Dynamic model via pipeline.WithInputShape on Engine, unshaped RunnerPool, and resized Runner.
	dynEng, err := litert.Open(ctx, testdataFixture(t, "simple_add_dynamic_shape.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dynEng.Close() }()

	type pair struct{ a, b []float32 }
	inSpec := pipeline.Input(func(bufs *pipeline.InputBuffers, in pair) error {
		if wErr := bufs.BufferByName("arg0").WriteSlice(in.a); wErr != nil {
			return wErr
		}
		return bufs.BufferByName("arg1").WriteSlice(in.b)
	})
	outSpec := pipeline.Output(func(res *pipeline.Result) ([]float32, error) {
		return res.Buffer(0).ReadSlice[float32]()
	})

	pEng, err := pipeline.New(dynEng, inSpec, outSpec,
		pipeline.WithInputShape("arg0", 2, 3),
		pipeline.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("pipeline.New(dynEng, WithInputShape): %v", err)
	}
	gotEng, err := pEng.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{10, 10, 10, 10, 10, 10}})
	if err != nil || len(gotEng) != 6 || gotEng[5] != 16 {
		t.Fatalf("pEng.Run = %v, %v", gotEng, err)
	}

	dynPool, err := dynEng.NewRunnerPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dynPool.Close() }()

	pPool, err := pipeline.New(dynPool, inSpec, outSpec,
		pipeline.WithInputShape("arg0", 2, 3),
		pipeline.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("pipeline.New(dynPool, WithInputShape): %v", err)
	}
	gotPool, err := pPool.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{20, 20, 20, 20, 20, 20}})
	if err != nil || len(gotPool) != 6 || gotPool[5] != 26 {
		t.Fatalf("pPool.Run = %v, %v", gotPool, err)
	}

	resizedRunner, err := dynEng.NewRunner(
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resizedRunner.Close() }()

	pRunner, err := pipeline.New(resizedRunner, inSpec, outSpec)
	if err != nil {
		t.Fatalf("pipeline.New(resizedRunner): %v", err)
	}
	gotRunner, err := pRunner.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{30, 30, 30, 30, 30, 30}})
	if err != nil || len(gotRunner) != 6 || gotRunner[5] != 36 {
		t.Fatalf("pRunner.Run = %v, %v", gotRunner, err)
	}

	// 2. Vector[float32] + Embedding(L2Normalize) on simple_l2_norm.tflite.
	vecEng, err := litert.Open(ctx, testdataFixture(t, "simple_l2_norm.tflite"),
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = vecEng.Close() }()

	pVec, err := pipeline.New(vecEng,
		pipeline.Vector[float32](),
		pipeline.Embedding(pipeline.L2Normalize()),
	)
	if err != nil {
		t.Fatalf("pipeline.New(Vector+Embedding): %v", err)
	}
	inVec := make([]float32, 768)
	for i := range inVec {
		inVec[i] = 2.0
	}
	outVec, err := pVec.Run(ctx, inVec)
	want := float32(1.0 / math.Sqrt(768))
	if err != nil || len(outVec) != 768 || math.Abs(float64(outVec[0]-want)) > 1e-4 {
		t.Fatalf("Vector+Embedding output[0]=%v len=%d err=%v", outVec[0], len(outVec), err)
	}
}

func makePatternRGBA(w, h int, mode string) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			var c color.RGBA
			switch mode {
			case "solid":
				c = color.RGBA{R: 220, G: 40, B: 30, A: 255}
			default:
				if ((x/16)+(y/16))%2 == 0 {
					c = color.RGBA{R: 240, G: 220, B: 40, A: 255}
				} else {
					c = color.RGBA{R: 20, G: 60, B: 200, A: 255}
				}
			}
			img.SetRGBA(x, y, c)
		}
	}
	return img
}

func encodePatternPNG(t *testing.T, w, h int, mode string) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, makePatternRGBA(w, h, mode)); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func buildStereoWAV16(sampleRate int, pcmPayload []byte) []byte {
	var body bytes.Buffer
	body.WriteString("WAVEfmt ")
	_ = binary.Write(&body, binary.LittleEndian, uint32(16))
	_ = binary.Write(&body, binary.LittleEndian, uint16(1))
	_ = binary.Write(&body, binary.LittleEndian, uint16(2))
	_ = binary.Write(&body, binary.LittleEndian, uint32(sampleRate))
	_ = binary.Write(&body, binary.LittleEndian, uint32(sampleRate*4))
	_ = binary.Write(&body, binary.LittleEndian, uint16(4))
	_ = binary.Write(&body, binary.LittleEndian, uint16(16))
	body.WriteString("data")
	_ = binary.Write(&body, binary.LittleEndian, uint32(len(pcmPayload)))
	body.Write(pcmPayload)

	var riff bytes.Buffer
	riff.WriteString("RIFF")
	_ = binary.Write(&riff, binary.LittleEndian, uint32(body.Len()))
	riff.Write(body.Bytes())
	return riff.Bytes()
}
