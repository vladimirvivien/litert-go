package pipeline

import (
	"context"
	"errors"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestPipelineDynamicShapesAndAuditFixes(t *testing.T) {
	ctx := context.Background()

	// 1. Labels(...) followed by LabelsFile("") must NOT wipe explicit labels.
	execScores := &fakeExecutor{
		sig: &sigInfo{
			key: "cls",
			inputs: []litert.TensorSpec{{
				Name: "img",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2, 2, 3}},
			}},
			outputs: []litert.TensorSpec{{
				Name: "scores",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3}},
			}},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			copy(outBufs[0].f32, []float32{float32(math.NaN()), 0.9, 0.2})
			return nil
		},
	}
	pLabels, err := New(execScores,
		Image(),
		Scores(Labels([]string{"zero", "one", "two"}), LabelsFile(""), ScoreRaw, MinScore(0.5)),
	)
	if err != nil {
		t.Fatalf("New with Labels + empty LabelsFile: %v", err)
	}
	resLabels, err := pLabels.Run(ctx, solidImage(4, 4, color.RGBA{R: 128, A: 255}))
	if err != nil {
		t.Fatal(err)
	}
	// NaN score must be filtered out by MinScore(0.5), and explicit label "one" preserved.
	if len(resLabels) != 1 || resLabels[0].Label != "one" {
		t.Fatalf("expected only 'one' (filtering NaN and preserving Labels), got %+v", resLabels)
	}

	// 2. Corrupt metadata error (ErrInvalidFlatbuffer) must NOT be silently swallowed.
	execBadMeta := &fakeExecutor{
		sig:     execScores.sig,
		metaErr: litert.ErrInvalidFlatbuffer,
	}
	if _, mErr := New(execBadMeta, Image(), Scores()); !errors.Is(mErr, litert.ErrInvalidFlatbuffer) {
		t.Fatalf("expected ErrInvalidFlatbuffer to surface, got %v", mErr)
	}

	// 3. Non-default signature index != 0 must not apply subgraph-0 metadata.
	execSig1 := &fakeExecutor{
		sig: &sigInfo{
			key:     "alt",
			index:   1,
			inputs:  execScores.sig.inputs,
			outputs: execScores.sig.outputs,
		},
		meta: &litert.ModelMetadata{
			Inputs: []litert.TensorMetadata{{
				Normalization: &litert.NormalizationStats{Mean: []float32{127.5}, Std: []float32{127.5}},
			}},
		},
	}
	pSig1, err := New(execSig1, Image(), Scores())
	if err != nil {
		t.Fatal(err)
	}
	// Should use default([0,1]) rather than subgraph-0 metadata norm.
	if got := pSig1.Describe(); !strings.Contains(got, "norm=default([0,1])") {
		t.Fatalf("sig index 1 should ignore subgraph-0 metadata, got %q", got)
	}

	// 4. Explicit MeanStd on uint8 image tensor must error.
	execU8 := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "img", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 4, 4, 3}}}},
			outputs: []litert.TensorSpec{{Name: "out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
	}
	if _, uErr := New(execU8, Image(MeanStd([3]float32{0, 0, 0}, [3]float32{1, 1, 1})), Scores()); !errors.Is(uErr, litert.ErrInvalidArgument) {
		t.Fatalf("MeanStd on uint8: expected ErrInvalidArgument, got %v", uErr)
	}

	// 5. Dynamic batch Image [-1, 4, 4, 3] succeeds on resizable executor and emits [1, 4, 4, 3].
	execDynBatch := &fakeExecutor{
		canResize: true,
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "img", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{-1, 4, 4, 3}}}},
			outputs: []litert.TensorSpec{{Name: "out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			if len(inBufs[0].u8) != 4*4*3 {
				return errors.New("unexpected resized image buffer length")
			}
			copy(outBufs[0].f32, []float32{0.2, 0.8})
			return nil
		},
	}
	pDynImg, err := New(execDynBatch, Image(), Scores(TopK(1)))
	if err != nil {
		t.Fatalf("dynamic batch Image bind: %v", err)
	}
	if _, runErr := pDynImg.Run(ctx, solidImage(8, 8, color.RGBA{R: 255, A: 255})); runErr != nil {
		t.Fatalf("dynamic batch Image run: %v", runErr)
	}
	if !execDynBatch.lastShapes["img"].Equal(tensor.Shape{1, 4, 4, 3}) {
		t.Fatalf("dynamic batch Image lastShapes = %v, want [1, 4, 4, 3]", execDynBatch.lastShapes["img"])
	}

	// Dynamic batch Image on non-resizable executor must reject.
	execDynBatchFixed := &fakeExecutor{canResize: false, sig: execDynBatch.sig}
	if _, fixErr := New(execDynBatchFixed, Image(), Scores()); !errors.Is(fixErr, litert.ErrInvalidArgument) {
		t.Fatalf("dynamic batch Image on non-resizable executor: expected ErrInvalidArgument, got %v", fixErr)
	}

	// 6. Dynamic Audio [-1] (YAMNet-style) and dynamic mel [-1, 64] + SampleRate(8000) AutoMel clamping.
	execDynWav := &fakeExecutor{
		canResize: true,
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "wav", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{-1}}}},
			outputs: []litert.TensorSpec{{Name: "scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			if len(inBufs[0].f32) != 1600 {
				return errors.New("unexpected waveform length")
			}
			copy(outBufs[0].f32, []float32{0.1, 0.9})
			return nil
		},
	}
	pDynWav, err := New(execDynWav, Audio(SampleRate(16000)), Scores(TopK(1)))
	if err != nil {
		t.Fatalf("dynamic Audio [-1] bind: %v", err)
	}
	if _, wavErr := pDynWav.Run(ctx, audio.PCM{Samples: make([]float32, 800), SampleRate: 8000, Channels: 1}); wavErr != nil {
		t.Fatalf("dynamic Audio [-1] run: %v", wavErr)
	}
	if !execDynWav.lastShapes["wav"].Equal(tensor.Shape{1600}) {
		t.Fatalf("dynamic Audio lastShapes = %v, want [1600]", execDynWav.lastShapes["wav"])
	}

	execDynMel := &fakeExecutor{
		canResize: true,
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "mel", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{-1, 64}}}},
			outputs: []litert.TensorSpec{{Name: "scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			copy(outBufs[0].f32, []float32{0.3, 0.7})
			return nil
		},
	}
	// SampleRate(8000) + AutoMel() must clamp MelHighHz to Nyquist (4000 Hz) instead of failing!
	pDynMel, err := New(execDynMel, Audio(SampleRate(8000), AutoMel()), Scores(TopK(1)))
	if err != nil {
		t.Fatalf("SampleRate(8000) + AutoMel() bind failed: %v", err)
	}
	pcm8k := audio.PCM{Samples: make([]float32, 800), SampleRate: 8000, Channels: 1}
	if _, melRunErr := pDynMel.Run(ctx, pcm8k); melRunErr != nil {
		t.Fatalf("dynamic mel run failed: %v", melRunErr)
	}
	if !execDynMel.lastShapes["mel"].Equal(tensor.Shape{3, 64}) {
		t.Fatalf("dynamic mel lastShapes = %v, want [3, 64]", execDynMel.lastShapes["mel"])
	}

	// AudioSamples + SampleRate without mel must error; conflicting SampleRate vs MelConfig must error.
	if _, asErr := New(execDynWav, AudioSamples(SampleRate(16000)), Scores()); !errors.Is(asErr, litert.ErrInvalidArgument) {
		t.Fatalf("AudioSamples(SampleRate) without mel: expected ErrInvalidArgument, got %v", asErr)
	}
	if _, mcErr := New(execDynMel, Audio(SampleRate(8000), MelConfig(audio.DefaultYAMNetConfig())), Scores()); !errors.Is(mcErr, litert.ErrInvalidArgument) {
		t.Fatalf("conflicting SampleRate vs MelConfig: expected ErrInvalidArgument, got %v", mcErr)
	}

	// 7. Dynamic Vector[float32] on [1, -1] resizes per call.
	execDynVec := &fakeExecutor{
		canResize: true,
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "x", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, -1}}}},
			outputs: []litert.TensorSpec{{Name: "y", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			outBufs[0].f32[0] = float32(len(inBufs[0].f32))
			outBufs[0].f32[1] = inBufs[0].f32[len(inBufs[0].f32)-1]
			return nil
		},
	}
	pDynVec, err := New(execDynVec, Vector[float32](), Embedding())
	if err != nil {
		t.Fatalf("dynamic Vector bind: %v", err)
	}
	outV, err := pDynVec.Run(ctx, []float32{1, 2, 3, 4, 5})
	if err != nil || len(outV) != 2 || outV[0] != 5 || outV[1] != 5 {
		t.Fatalf("dynamic Vector run = %v, %v", outV, err)
	}
	if !execDynVec.lastShapes["x"].Equal(tensor.Shape{1, 5}) {
		t.Fatalf("dynamic Vector lastShapes = %v, want [1, 5]", execDynVec.lastShapes["x"])
	}

	// 8. SSD audit fixes: non-label AssociatedFile on scores must NOT collide with classes;
	// NaN scores filtered, fractional classID rounded, un-inferrable SSD layout errors instead of guessing.
	execSSDCollision := &fakeExecutor{
		sig: &sigInfo{
			inputs: []litert.TensorSpec{{Name: "img", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 100, 100, 3}}}},
			outputs: []litert.TensorSpec{
				{Name: "scores_out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
				{Name: "boxes_out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2, 4}}},
				{Name: "classes_out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
				{Name: "count_out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{-1}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{
					Name:              "scores_out",
					ScoreThresholding: &litert.ScoreThresholding{GlobalThreshold: 0.5},
					AssociatedFiles:   []litert.AssociatedFile{{Name: "calib.txt", Type: "TENSOR_VALUE_CALIBRATION"}},
				},
				{Name: "boxes_out", Content: &litert.ContentProperties{Type: litert.ContentBoundingBox, BoundingBox: &litert.BoundingBoxProperties{Index: []uint32{1, 0, 3, 2}, Type: litert.BoundingBoxBoundaries, CoordinateType: litert.CoordinateRatio}}},
				{Name: "classes_out", AssociatedFiles: []litert.AssociatedFile{{Name: "labels.txt", Type: "TENSOR_AXIS_LABELS", Data: []byte("cat\ndog\n")}}},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			copy(outBufs[0].f32, []float32{float32(math.NaN()), 0.95})
			copy(outBufs[1].f32, []float32{0.1, 0.1, 0.5, 0.5, 0.2, 0.2, 0.8, 0.8})
			copy(outBufs[2].f32, []float32{0.0, 0.9999})
			outBufs[3].f32 = []float32{2}
			return nil
		},
	}
	pSSD, err := New(execSSDCollision, Image(), SSD())
	if err != nil {
		t.Fatalf("reordered SSD with calibration file bind: %v", err)
	}
	dets, err := pSSD.Run(ctx, solidImage(100, 100, color.RGBA{R: 50, A: 255}))
	if err != nil {
		t.Fatalf("reordered SSD run: %v", err)
	}
	if len(dets) != 1 || dets[0].ClassID != 1 || dets[0].Label != "dog" {
		t.Fatalf("expected single rounded dog detection (filtering NaN), got %+v", dets)
	}

	// Un-inferrable SSD (no tensor ending in 4) must error instead of silently using indices 0,1,2.
	execBadSSD := &fakeExecutor{
		sig: &sigInfo{
			inputs: []litert.TensorSpec{{Name: "img", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 10, 10, 3}}}},
			outputs: []litert.TensorSpec{
				{Name: "a", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
				{Name: "b", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
				{Name: "c", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
			},
		},
	}
	if _, ssdErr := New(execBadSSD, Image(), SSD()); !errors.Is(ssdErr, litert.ErrInvalidArgument) {
		t.Fatalf("un-inferrable SSD layout: expected ErrInvalidArgument, got %v", ssdErr)
	}

	// 9. TFLite_Detection_PostProcess SSD models with empty placeholder FlatBuffer output shapes []
	// and opaque graph names (StatefulPartitionedCall:3..0) must resolve accurately from TFLITE_METADATA
	// without confusing empty-shape scores for count.
	execEmptyShapeSSD := &fakeExecutor{
		sig: &sigInfo{
			inputs: []litert.TensorSpec{{Name: "serving_default_images:0", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 100, 100, 3}}}},
			outputs: []litert.TensorSpec{
				{Name: "StatefulPartitionedCall:3", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "StatefulPartitionedCall:2", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "StatefulPartitionedCall:1", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "StatefulPartitionedCall:0", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{
					Name: "location",
					Content: &litert.ContentProperties{
						Type: litert.ContentBoundingBox,
						BoundingBox: &litert.BoundingBoxProperties{
							Index:          []uint32{1, 0, 3, 2},
							Type:           litert.BoundingBoxBoundaries,
							CoordinateType: litert.CoordinateRatio,
						},
					},
				},
				{Name: "category", AssociatedFiles: []litert.AssociatedFile{{Name: "labelmap.txt", Type: "TENSOR_VALUE_LABELS", Data: []byte("person\ncar\n")}}},
				{Name: "score"},
				{Name: "number of detections"},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			outBufs[0].f32 = []float32{0.1, 0.2, 0.5, 0.8}
			outBufs[1].f32 = []float32{1}
			outBufs[2].f32 = []float32{0.88}
			outBufs[3].f32 = []float32{1}
			return nil
		},
	}
	pEmptySSD, err := New(execEmptyShapeSSD, Image(), SSD(Threshold(0.5)))
	if err != nil {
		t.Fatalf("empty-shape SSD bind: %v", err)
	}
	if desc := pEmptySSD.Describe(); !strings.Contains(desc, "boxes=StatefulPartitionedCall:3 classes=StatefulPartitionedCall:2 scores=StatefulPartitionedCall:1") ||
		!strings.Contains(desc, "count=StatefulPartitionedCall:0") {
		t.Fatalf("unexpected empty-shape SSD mapping: %q", desc)
	}
	emptyDets, err := pEmptySSD.Run(ctx, solidImage(100, 100, color.RGBA{R: 100, A: 255}))
	if err != nil || len(emptyDets) != 1 || emptyDets[0].Label != "car" || math.Abs(float64(emptyDets[0].Score-0.88)) > 1e-5 {
		t.Fatalf("empty-shape SSD run = %+v, err=%v", emptyDets, err)
	}

	// Reordered empty-shape SSD outputs: [score, location, number of detections, category].
	execReorderedEmptySSD := &fakeExecutor{
		sig: &sigInfo{
			inputs: execEmptyShapeSSD.sig.inputs,
			outputs: []litert.TensorSpec{
				{Name: "o0", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "o1", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "o2", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
				{Name: "o3", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{Name: "score"},
				execEmptyShapeSSD.meta.Outputs[0],
				{Name: "number of detections"},
				execEmptyShapeSSD.meta.Outputs[1],
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			outBufs[0].f32 = []float32{0.92}
			outBufs[1].f32 = []float32{0.2, 0.1, 0.7, 0.6}
			outBufs[2].f32 = []float32{1}
			outBufs[3].f32 = []float32{0}
			return nil
		},
	}
	pReordEmpty, err := New(execReorderedEmptySSD, Image(), SSD(Threshold(0.5)))
	if err != nil {
		t.Fatalf("reordered empty-shape SSD bind: %v", err)
	}
	if desc := pReordEmpty.Describe(); !strings.Contains(desc, "boxes=o1 classes=o3 scores=o0") || !strings.Contains(desc, "count=o2") {
		t.Fatalf("unexpected reordered empty-shape SSD mapping: %q", desc)
	}
	reordDets, err := pReordEmpty.Run(ctx, solidImage(100, 100, color.RGBA{G: 100, A: 255}))
	if err != nil || len(reordDets) != 1 || reordDets[0].Label != "person" || math.Abs(float64(reordDets[0].Score-0.92)) > 1e-5 {
		t.Fatalf("reordered empty-shape SSD run = %+v, err=%v", reordDets, err)
	}
}

func TestLiveDynamicPipelineWithInputShapeAndResizedRunner(t *testing.T) {
	libDir := os.Getenv("LITERT_LIB")
	if libDir == "" {
		t.Skip("set LITERT_LIB to run live LiteRT pipeline integration tests")
	}
	ctx := context.Background()
	modelPath := filepath.Join("..", "..", "testdata", "simple_add_dynamic_shape.tflite")

	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	type pair struct{ a, b []float32 }
	inSpec := Input(func(bufs *InputBuffers, in pair) error {
		if wErr := bufs.BufferByName("arg0").WriteSlice(in.a); wErr != nil {
			return wErr
		}
		return bufs.BufferByName("arg1").WriteSlice(in.b)
	})
	outSpec := Output(func(res *Result) ([]float32, error) {
		return res.Buffer(0).ReadSlice[float32]()
	})

	// 1. Engine + pipeline.WithInputShape.
	pEng, err := New(eng, inSpec, outSpec,
		WithInputShape("arg0", 2, 3),
		WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("pipeline.New(eng, WithInputShape): %v", err)
	}
	got, err := pEng.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{10, 10, 10, 10, 10, 10}})
	if err != nil || len(got) != 6 || got[5] != 16 {
		t.Fatalf("pEng.Run = %v, %v", got, err)
	}

	// 2. Unshaped RunnerPool + pipeline.WithInputShape.
	pool, err := eng.NewRunnerPool(2)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = pool.Close() }()

	pPool, err := New(pool, inSpec, outSpec,
		WithInputShape("arg0", 2, 3),
		WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatalf("pipeline.New(pool, WithInputShape): %v", err)
	}
	gotPool, err := pPool.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{20, 20, 20, 20, 20, 20}})
	if err != nil || len(gotPool) != 6 || gotPool[5] != 26 {
		t.Fatalf("pPool.Run = %v, %v", gotPool, err)
	}

	// 3. Resized *litert.Runner exposes concrete signature to pipeline.New; conflicting WithInputShape rejects.
	runner, err := eng.NewRunner(
		litert.WithInputShape("arg0", 2, 3),
		litert.WithInputShape("arg1", 2, 3),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = runner.Close() }()

	if _, cErr := New(runner, inSpec, outSpec, WithInputShape("arg0", 4, 5)); !errors.Is(cErr, litert.ErrInvalidArgument) {
		t.Fatalf("conflicting WithInputShape on fixed Runner: expected ErrInvalidArgument, got %v", cErr)
	}
	pRun, err := New(runner, inSpec, outSpec)
	if err != nil {
		t.Fatalf("pipeline.New(resizedRunner): %v", err)
	}
	gotRun, err := pRun.Run(ctx, pair{a: []float32{1, 2, 3, 4, 5, 6}, b: []float32{30, 30, 30, 30, 30, 30}})
	if err != nil || len(gotRun) != 6 || gotRun[5] != 36 {
		t.Fatalf("pRun.Run = %v, %v", gotRun, err)
	}
}
