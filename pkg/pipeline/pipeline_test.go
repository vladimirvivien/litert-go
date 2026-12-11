package pipeline

import (
	"context"
	"errors"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/audio"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
	"github.com/vladimirvivien/litert-go/pkg/vision"
)

type memBuf struct {
	dtype litert.ElementType
	f32   []float32
	u8    []uint8
	i8    []int8
	i32   []int32
}

func newMemBuf(spec litert.TensorSpec) *memBuf {
	elems, ok := spec.Type.NumElements()
	if !ok || elems < 0 {
		elems = 0
	}
	b := &memBuf{dtype: spec.Type.ElementType}
	switch spec.Type.ElementType {
	case litert.ElementFloat32:
		b.f32 = make([]float32, elems)
	case litert.ElementUInt8:
		b.u8 = make([]uint8, elems)
	case litert.ElementInt8:
		b.i8 = make([]int8, elems)
	case litert.ElementInt32:
		b.i32 = make([]int32, elems)
	}
	return b
}

func (b *memBuf) raw() *litert.TensorBuffer { return nil }

func (b *memBuf) viewWriteFloat32(fn func([]float32) error) error {
	if b.dtype != litert.ElementFloat32 {
		return errors.New("expected float32 buffer")
	}
	return fn(b.f32)
}

func (b *memBuf) viewWriteUint8(fn func([]uint8) error) error {
	if b.dtype != litert.ElementUInt8 {
		return errors.New("expected uint8 buffer")
	}
	return fn(b.u8)
}

func (b *memBuf) viewWriteInt8(fn func([]int8) error) error {
	if b.dtype != litert.ElementInt8 {
		return errors.New("expected int8 buffer")
	}
	return fn(b.i8)
}

func (b *memBuf) viewReadFloat32(fn func([]float32) error) error {
	if b.dtype != litert.ElementFloat32 {
		return errors.New("expected float32 buffer")
	}
	return fn(b.f32)
}

func (b *memBuf) viewReadUint8(fn func([]uint8) error) error {
	if b.dtype != litert.ElementUInt8 {
		return errors.New("expected uint8 buffer")
	}
	return fn(b.u8)
}

func (b *memBuf) viewReadInt8(fn func([]int8) error) error {
	if b.dtype != litert.ElementInt8 {
		return errors.New("expected int8 buffer")
	}
	return fn(b.i8)
}

func (b *memBuf) writeAny(v any) error {
	switch s := v.(type) {
	case []float32:
		if b.dtype != litert.ElementFloat32 {
			return errors.New("expected float32 buffer")
		}
		copy(b.f32, s)
	case []int32:
		if b.dtype != litert.ElementInt32 {
			return errors.New("expected int32 buffer")
		}
		copy(b.i32, s)
	case []uint8:
		if b.dtype != litert.ElementUInt8 {
			return errors.New("expected uint8 buffer")
		}
		copy(b.u8, s)
	case []int8:
		if b.dtype != litert.ElementInt8 {
			return errors.New("expected int8 buffer")
		}
		copy(b.i8, s)
	default:
		return errors.New("unsupported memBuf slice type")
	}
	return nil
}

type fakeExecutor struct {
	sig        *sigInfo
	meta       *litert.ModelMetadata
	metaErr    error
	canResize  bool
	lastShapes map[string]tensor.Shape
	invoke     func(ctx context.Context, inBufs, outBufs []*memBuf) error
}

func (f *fakeExecutor) ParsedMetadata() (*litert.ModelMetadata, error) {
	return f.meta, f.metaErr
}

func (f *fakeExecutor) resolveInternal(_ sigSelector) (*resolvedExecutor, error) {
	return &resolvedExecutor{
		sig:       f.sig,
		canResize: f.canResize,
		run: func(ctx context.Context, shapes map[string]tensor.Shape, fn func(*execCtx) error) error {
			f.lastShapes = shapes
			inM := make([]*memBuf, len(f.sig.inputs))
			inI := make([]tensorBuf, len(f.sig.inputs))
			for i, sp := range f.sig.inputs {
				if dims, ok := shapes[sp.Name]; ok {
					sp.Type.Shape = dims.Clone()
				}
				inM[i] = newMemBuf(sp)
				inI[i] = inM[i]
			}
			outM := make([]*memBuf, len(f.sig.outputs))
			outI := make([]tensorBuf, len(f.sig.outputs))
			for i, sp := range f.sig.outputs {
				outM[i] = newMemBuf(sp)
				outI[i] = outM[i]
			}
			ec := &execCtx{
				inBufs:  inI,
				outBufs: outI,
				invoke: func(runCtx context.Context) error {
					if f.invoke != nil {
						return f.invoke(runCtx, inM, outM)
					}
					return nil
				},
			}
			return fn(ec)
		},
	}, nil
}

type fakePoolSlot struct {
	in  []*memBuf
	out []*memBuf
}

type fakePoolExecutor struct {
	sig    *sigInfo
	meta   *litert.ModelMetadata
	slots  chan *fakePoolSlot
	invoke func(ctx context.Context, inBufs, outBufs []*memBuf) error
}

func newFakePoolExecutor(sig *sigInfo, meta *litert.ModelMetadata, size int, invoke func(context.Context, []*memBuf, []*memBuf) error) *fakePoolExecutor {
	slots := make(chan *fakePoolSlot, size)
	for range size {
		inM := make([]*memBuf, len(sig.inputs))
		for i, sp := range sig.inputs {
			inM[i] = newMemBuf(sp)
		}
		outM := make([]*memBuf, len(sig.outputs))
		for i, sp := range sig.outputs {
			outM[i] = newMemBuf(sp)
		}
		slots <- &fakePoolSlot{in: inM, out: outM}
	}
	return &fakePoolExecutor{sig: sig, meta: meta, slots: slots, invoke: invoke}
}

func (p *fakePoolExecutor) ParsedMetadata() (*litert.ModelMetadata, error) {
	return p.meta, nil
}

func (p *fakePoolExecutor) resolveInternal(_ sigSelector) (*resolvedExecutor, error) {
	return &resolvedExecutor{
		sig:       p.sig,
		canResize: true,
		run: func(ctx context.Context, _ map[string]tensor.Shape, fn func(*execCtx) error) error {
			slot := <-p.slots
			defer func() { p.slots <- slot }()
			inI := make([]tensorBuf, len(slot.in))
			for i, b := range slot.in {
				inI[i] = b
			}
			outI := make([]tensorBuf, len(slot.out))
			for i, b := range slot.out {
				outI[i] = b
			}
			return fn(&execCtx{
				inBufs:  inI,
				outBufs: outI,
				invoke: func(runCtx context.Context) error {
					return p.invoke(runCtx, slot.in, slot.out)
				},
			})
		},
	}, nil
}

func solidImage(w, h int, c color.RGBA) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, c)
		}
	}
	return img
}

func TestImageAndScoresPipeline(t *testing.T) {
	ctx := context.Background()
	img := solidImage(8, 4, color.RGBA{R: 255, G: 128, B: 0, A: 255})

	// Test float32 normalization precedence: Explicit MeanStd > TFLITE_METADATA > default [0,1].
	var capturedF32 []float32
	execF32 := &fakeExecutor{
		sig: &sigInfo{
			key: "serving_default",
			inputs: []litert.TensorSpec{{
				Name: "image",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2, 2, 3}},
			}},
			outputs: []litert.TensorSpec{{
				Name: "logits",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3}},
			}},
		},
		meta: &litert.ModelMetadata{
			Inputs: []litert.TensorMetadata{{
				Name:          "image",
				Normalization: &litert.NormalizationStats{Mean: []float32{127.5}, Std: []float32{127.5}},
			}},
			Outputs: []litert.TensorMetadata{{
				Name:              "logits",
				ScoreThresholding: &litert.ScoreThresholding{GlobalThreshold: 0.2},
				AssociatedFiles: []litert.AssociatedFile{{
					Type: "TENSOR_AXIS_LABELS",
					Data: []byte("bg\ncat\ndog\n"),
				}},
			}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			capturedF32 = slices.Clone(inBufs[0].f32)
			// Raw logits -> softmax in ScoreAuto mode.
			copy(outBufs[0].f32, []float32{0.1, 3.0, 1.0})
			return nil
		},
	}

	// Metadata normalization + metadata threshold + metadata labels.
	pMeta, err := New(execF32, Image(Resize(vision.ResizeCenterCrop)), Scores(TopK(3)))
	if err != nil {
		t.Fatal(err)
	}
	resMeta, err := pMeta.Run(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(capturedF32[0]-1.0)) > 1e-4 || math.Abs(float64(capturedF32[2]+1.0)) > 1e-4 {
		t.Fatalf("metadata MeanStd = %v, want ~[1, ~0, -1]", capturedF32[:3])
	}
	if len(resMeta) != 1 || resMeta[0].Label != "cat" {
		t.Fatalf("expected metadata GlobalThreshold 0.2 to keep only cat (bg/dog < 0.2), got %+v", resMeta)
	}
	if !strings.Contains(pMeta.Describe(), "norm=metadata") {
		t.Fatalf("Describe missing norm=metadata: %q", pMeta.Describe())
	}

	// Explicit MeanStd overrides metadata; Explicit MinScore overrides metadata threshold;
	// Explicit Labels overrides metadata labels; ScoreRaw skips softmax.
	pExp, err := New(execF32,
		Image(ChannelOrder(vision.OrderBGR), MeanStd([3]float32{0, 0, 0}, [3]float32{1, 1, 1})),
		Scores(TopK(3), ScoreRaw, MinScore(0.5), Labels([]string{"X", "Y", "Z"})),
	)
	if err != nil {
		t.Fatal(err)
	}
	resExp, err := pExp.Run(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if capturedF32[0] != 0 || capturedF32[1] != 128 || capturedF32[2] != 255 {
		t.Fatalf("explicit BGR [0..255] = %v, want [0,128,255]", capturedF32[:3])
	}
	if len(resExp) != 2 || resExp[0].Label != "Y" || resExp[0].Score != 3.0 || resExp[1].Label != "Z" {
		t.Fatalf("explicit Scores override mismatch: %+v", resExp)
	}

	// Default normalization when metadata absent + LabelsFile.
	labelFile := filepath.Join(t.TempDir(), "labels.txt")
	if wErr := os.WriteFile(labelFile, []byte("first\r\nsecond\r\nthird\n"), 0o600); wErr != nil {
		t.Fatal(wErr)
	}
	execNoMeta := &fakeExecutor{
		sig:     execF32.sig,
		metaErr: litert.ErrNotFound,
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			capturedF32 = slices.Clone(inBufs[0].f32)
			// Already a valid probability distribution -> preserved by ScoreAuto.
			copy(outBufs[0].f32, []float32{0.1, 0.7, 0.2})
			return nil
		},
	}
	pFile, err := New(execNoMeta, Image(), Scores(TopK(2), LabelsFile(labelFile)))
	if err != nil {
		t.Fatal(err)
	}
	resFile, err := pFile.Run(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(capturedF32[0]-1.0)) > 1e-5 || math.Abs(float64(capturedF32[2])) > 1e-5 {
		t.Fatalf("default [0,1] norm = %v", capturedF32[:3])
	}
	if len(resFile) != 2 || resFile[0].Label != "second" || math.Abs(float64(resFile[0].Score-0.7)) > 1e-5 {
		t.Fatalf("LabelsFile ScoreAuto mismatch: %+v", resFile)
	}

	// Empty LabelsFile("") falls back gracefully without error.
	if _, err = New(execNoMeta, Image(), Scores(LabelsFile(""))); err != nil {
		t.Fatalf("LabelsFile(\"\") should fall back cleanly, got %v", err)
	}
	// Missing non-empty LabelsFile fails in New.
	if _, err = New(execNoMeta, Image(), Scores(LabelsFile(filepath.Join(t.TempDir(), "missing.txt")))); err == nil {
		t.Fatal("expected missing LabelsFile error")
	}
}

func TestImageQuantizedGrayscaleAndValidation(t *testing.T) {
	ctx := context.Background()
	img := solidImage(4, 4, color.RGBA{R: 255, G: 0, B: 0, A: 255})

	// 1-channel Grayscale + uint8 input + quantized uint8 output + ColorSpaceGrayscale metadata.
	var gotU8 []uint8
	execGray := &fakeExecutor{
		sig: &sigInfo{
			key: "gray",
			inputs: []litert.TensorSpec{{
				Name: "img",
				Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 2, 2, 1}},
			}},
			outputs: []litert.TensorSpec{{
				Name:         "scores",
				Type:         litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 2}},
				Quantization: litert.Quantization{Type: litert.QuantPerTensor, Scale: 0.01, ZeroPoint: 0},
			}},
		},
		meta: &litert.ModelMetadata{
			Inputs: []litert.TensorMetadata{{
				Content: &litert.ContentProperties{
					Type:  litert.ContentImage,
					Image: &litert.ImageProperties{ColorSpace: litert.ColorSpaceGrayscale},
				},
			}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			gotU8 = slices.Clone(inBufs[0].u8)
			copy(outBufs[0].u8, []uint8{20, 80}) // 0.20 and 0.80 -> preserved by ScoreAuto
			return nil
		},
	}

	pGray, err := New(execGray, Image(), Scores(TopK(2), Labels([]string{"neg", "pos"})))
	if err != nil {
		t.Fatal(err)
	}
	res, err := pGray.Run(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotU8) != 4 || gotU8[0] != 76 {
		t.Fatalf("grayscale uint8 = %v, want [76 76 76 76]", gotU8)
	}
	if len(res) != 2 || res[0].Label != "pos" || math.Abs(float64(res[0].Score-0.8)) > 1e-4 {
		t.Fatalf("quantized uint8 scores = %+v", res)
	}
	if !strings.Contains(pGray.Describe(), "GRAY(metadata)") {
		t.Fatalf("expected GRAY(metadata) in Describe, got %q", pGray.Describe())
	}

	// Signed int8 input & quantized int8 ScoreSoftmax output.
	var gotI8 []int8
	execI8 := &fakeExecutor{
		sig: &sigInfo{
			inputs: []litert.TensorSpec{{
				Name: "in",
				Type: litert.TensorType{ElementType: litert.ElementInt8, Shape: tensor.Shape{2, 2, 3}},
			}},
			outputs: []litert.TensorSpec{{
				Name:         "out",
				Type:         litert.TensorType{ElementType: litert.ElementInt8, Shape: tensor.Shape{1, 2}},
				Quantization: litert.Quantization{Type: litert.QuantPerTensor, Scale: 0.5, ZeroPoint: 0},
			}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			gotI8 = slices.Clone(inBufs[0].i8)
			copy(outBufs[0].i8, []int8{-2, 4}) // dequantized logits [-1.0, 2.0]
			return nil
		},
	}
	pI8, err := New(execI8, Image(), Scores(ScoreSoftmax))
	if err != nil {
		t.Fatal(err)
	}
	resI8, err := pI8.Run(ctx, img)
	if err != nil {
		t.Fatal(err)
	}
	if gotI8[0] != 127 || gotI8[1] != -128 || gotI8[2] != -128 {
		t.Fatalf("int8 pixel = %v, want [127 -128 -128]", gotI8[:3])
	}
	if resI8[0].Index != 1 || math.Abs(float64(resI8[0].Score+resI8[1].Score-1.0)) > 1e-5 {
		t.Fatalf("int8 softmax scores = %+v", resI8)
	}

	// Error cases on Image / Scores binding.
	bad3Ch := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "in", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 4, 4, 3}}}},
			outputs: []litert.TensorSpec{{Name: "out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
	}
	if _, bErr := New(bad3Ch, Image(Grayscale()), Scores()); bErr == nil {
		t.Fatal("expected error for Grayscale() on 3-channel tensor")
	}
	if _, bErr := New(bad3Ch, Image(MeanStd([3]float32{}, [3]float32{1, 0, 1})), Scores()); bErr == nil {
		t.Fatal("expected error for zero Std in MeanStd")
	}
	if _, bErr := New(bad3Ch, Image(), Scores(TopK(0))); bErr == nil {
		t.Fatal("expected error for TopK(0)")
	}
	badBatch := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "in", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{2, 4, 4, 3}}}},
			outputs: []litert.TensorSpec{{Name: "out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
	}
	if _, bErr := New(badBatch, Image(), Scores()); bErr == nil {
		t.Fatal("expected error for batch=2")
	}
	badDyn := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "in", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, -1, 224, 3}}}},
			outputs: []litert.TensorSpec{{Name: "out", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}}},
		},
	}
	if _, bErr := New(badDyn, Image(), Scores()); bErr == nil {
		t.Fatal("expected error for dynamic height")
	}
}

func TestSSDPipelineMetadataAndUnletterbox(t *testing.T) {
	ctx := context.Background()

	// Test 1: 4-output letterbox auto-unletterboxing + BoundingBoxProperties + metadata threshold.
	// Wide 400x200 image letterboxed into 200x200: active Y=[0.25, 0.75], X=[0, 1].
	wide := solidImage(400, 200, color.RGBA{R: 120, G: 200, B: 80, A: 255})
	execSSD4 := &fakeExecutor{
		sig: &sigInfo{
			key: "ssd4",
			inputs: []litert.TensorSpec{{
				Name: "img",
				Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 200, 200, 3}},
			}},
			outputs: []litert.TensorSpec{
				{Name: "boxes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3, 4}}},
				{Name: "classes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3}}},
				{Name: "scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3}}},
				{Name: "count", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{
					Name: "boxes",
					Content: &litert.ContentProperties{
						Type: litert.ContentBoundingBox,
						BoundingBox: &litert.BoundingBoxProperties{
							Index:          []uint32{1, 0, 3, 2}, // TFLite SSD [top,left,bottom,right]
							Type:           litert.BoundingBoxBoundaries,
							CoordinateType: litert.CoordinateRatio,
						},
					},
				},
				{
					Name:            "classes",
					AssociatedFiles: []litert.AssociatedFile{{Type: "TENSOR_AXIS_LABELS", Data: []byte("person\ncar\n")}},
				},
				{
					Name:              "scores",
					ScoreThresholding: &litert.ScoreThresholding{GlobalThreshold: 0.4},
				},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			// Two overlapping class-0 boxes + one class-1 box below threshold.
			copy(outBufs[0].f32, []float32{
				0.25, 0.0, 0.75, 1.0, // overlaps tightly with box 1
				0.25, 0.02, 0.75, 0.98,
				0.1, 0.1, 0.4, 0.4,
			})
			copy(outBufs[1].f32, []float32{0, 0, 1})
			copy(outBufs[2].f32, []float32{0.9, 0.75, 0.3})
			outBufs[3].f32[0] = 3
			return nil
		},
	}

	pLB, err := New(execSSD4,
		Image(Resize(vision.ResizeLetterbox)),
		SSD(NMS(0.5)),
	)
	if err != nil {
		t.Fatal(err)
	}
	detsLB, err := pLB.Run(ctx, wide)
	if err != nil {
		t.Fatal(err)
	}
	// Box 1 suppressed by NMS, Box 2 filtered by metadata threshold 0.4, Box 0 unletterboxed to [0,0,1,1].
	if len(detsLB) != 1 || detsLB[0].Label != "person" {
		t.Fatalf("expected 1 unletterboxed person detection, got %+v", detsLB)
	}
	if math.Abs(float64(detsLB[0].Box.YMin)) > 1e-4 || math.Abs(float64(detsLB[0].Box.YMax-1.0)) > 1e-4 {
		t.Fatalf("expected unletterboxed Y=[0,1], got %+v", detsLB[0].Box)
	}

	// Paired with ResizeStretch -> must NOT unletterbox!
	pStretch, err := New(execSSD4, Image(Resize(vision.ResizeStretch)), SSD(NMS(0.5)))
	if err != nil {
		t.Fatal(err)
	}
	detsStretch, err := pStretch.Run(ctx, wide)
	if err != nil {
		t.Fatal(err)
	}
	if len(detsStretch) != 1 || math.Abs(float64(detsStretch[0].Box.YMin-0.25)) > 1e-5 {
		t.Fatalf("expected un-unletterboxed YMin=0.25 under ResizeStretch, got %+v", detsStretch)
	}

	// Test 2: Reordered 3-output EfficientDet-like signature + UpperLeft + CoordinatePixel + ClassAgnosticNMS vs NoNMS.
	execReordered := &fakeExecutor{
		sig: &sigInfo{
			inputs: []litert.TensorSpec{{
				Name: "img",
				Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 100, 200, 3}},
			}},
			outputs: []litert.TensorSpec{
				{Name: "scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
				{Name: "boxes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2, 4}}},
				{Name: "classes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{Name: "scores"},
				{
					Name: "boxes",
					Content: &litert.ContentProperties{
						Type: litert.ContentBoundingBox,
						BoundingBox: &litert.BoundingBoxProperties{
							Index:          []uint32{0, 1, 2, 3}, // left, top, width, height
							Type:           litert.BoundingBoxUpperLeft,
							CoordinateType: litert.CoordinatePixel,
						},
					},
				},
				{Name: "classes"},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			copy(outBufs[0].f32, []float32{0.9, 0.8})
			// Overlapping boxes in pixels (img is 200x100): both at (left=20, top=10, w=100, h=50)
			copy(outBufs[1].f32, []float32{
				20, 10, 100, 50,
				22, 12, 100, 50,
			})
			copy(outBufs[2].f32, []float32{0, 1}) // different classes
			return nil
		},
	}

	pAgnostic, err := New(execReordered, Image(), SSD(Threshold(0.5), ClassAgnosticNMS(0.5)))
	if err != nil {
		t.Fatal(err)
	}
	detsAg, err := pAgnostic.Run(ctx, wide)
	if err != nil {
		t.Fatal(err)
	}
	if len(detsAg) != 1 || detsAg[0].Label != "class_0" {
		t.Fatalf("ClassAgnosticNMS should suppress class 1 overlapping box, got %+v", detsAg)
	}
	// Pixel box (x=20,y=10,w=100,h=50) on 200x100 -> [YMin=0.1, XMin=0.1, YMax=0.6, XMax=0.6]
	gotBox := detsAg[0].Box
	if math.Abs(float64(gotBox.XMin-0.1)) > 1e-4 || math.Abs(float64(gotBox.YMin-0.1)) > 1e-4 ||
		math.Abs(float64(gotBox.XMax-0.6)) > 1e-4 || math.Abs(float64(gotBox.YMax-0.6)) > 1e-4 {
		t.Fatalf("UpperLeft+CoordinatePixel box = %+v, want [0.1,0.1,0.6,0.6]", gotBox)
	}

	pNoNMS, err := New(execReordered, Image(), SSD(Threshold(0.5), NoNMS(), OutputIndices(1, 2, 0, -1)))
	if err != nil {
		t.Fatal(err)
	}
	detsNoNMS, err := pNoNMS.Run(ctx, wide)
	if err != nil || len(detsNoNMS) != 2 {
		t.Fatalf("NoNMS should keep both boxes, got %+v (err=%v)", detsNoNMS, err)
	}

	// Test 3: BoundingBoxCenter decoding and OutputIndices validation errors.
	execCenter := &fakeExecutor{
		sig: execReordered.sig,
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{Name: "scores"},
				{
					Name: "boxes",
					Content: &litert.ContentProperties{
						Type: litert.ContentBoundingBox,
						BoundingBox: &litert.BoundingBoxProperties{
							Type:           litert.BoundingBoxCenter, // empty Index defaults to {0,1,2,3}
							CoordinateType: litert.CoordinateRatio,
						},
					},
				},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			copy(outBufs[0].f32, []float32{0.8, 0.1})
			copy(outBufs[1].f32, []float32{0.5, 0.5, 0.4, 0.2}) // cx=0.5, cy=0.5, w=0.4, h=0.2 -> [0.4, 0.3, 0.6, 0.7]
			copy(outBufs[2].f32, []float32{0, 0})
			return nil
		},
	}
	pCenter, err := New(execCenter, Image(), SSD(Threshold(0.5)))
	if err != nil {
		t.Fatal(err)
	}
	detsCenter, err := pCenter.Run(ctx, wide)
	if err != nil || len(detsCenter) != 1 {
		t.Fatalf("BoundingBoxCenter failed: %+v err=%v", detsCenter, err)
	}
	b := detsCenter[0].Box
	if math.Abs(float64(b.XMin-0.3)) > 1e-4 || math.Abs(float64(b.YMin-0.4)) > 1e-4 ||
		math.Abs(float64(b.XMax-0.7)) > 1e-4 || math.Abs(float64(b.YMax-0.6)) > 1e-4 {
		t.Fatalf("BoundingBoxCenter box = %+v, want [0.4,0.3,0.7,0.6]", b)
	}

	if _, bErr := New(execSSD4, Image(), SSD(OutputIndices(0, 0, 2, 3))); bErr == nil {
		t.Fatal("expected duplicate OutputIndices error")
	}
	if _, bErr := New(execSSD4, Image(), SSD(OutputIndices(0, 1, 2, 9))); bErr == nil {
		t.Fatal("expected out-of-range OutputIndices error")
	}
	if _, bErr := New(execSSD4, Image(), SSD(NMS(0))); bErr == nil {
		t.Fatal("expected NMS(0) error")
	}
}

func TestAudioVectorEmbeddingAndCustom(t *testing.T) {
	ctx := context.Background()

	// Audio with AudioProperties metadata (8 kHz) overridden by explicit SampleRate(16000) + AutoMel(64).
	var audioBuf []float32
	execMel := &fakeExecutor{
		sig: &sigInfo{
			key: "audio",
			inputs: []litert.TensorSpec{{
				Name: "mel",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 64}},
			}},
			outputs: []litert.TensorSpec{{
				Name: "scores",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 2}},
			}},
		},
		meta: &litert.ModelMetadata{
			Inputs: []litert.TensorMetadata{{
				Content: &litert.ContentProperties{
					Type:  litert.ContentAudio,
					Audio: &litert.AudioProperties{SampleRate: 8000, Channels: 1},
				},
			}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			audioBuf = slices.Clone(inBufs[0].f32)
			copy(outBufs[0].f32, []float32{0.2, 0.8})
			return nil
		},
	}

	// Stereo 8 kHz input of 0.1s (800 stereo frames) -> resampled to 16 kHz (~1600 mono samples -> multiple mel frames, padded/truncated into 64 floats).
	pcm := audio.PCM{
		Samples:    make([]float32, 800*2),
		SampleRate: 8000,
		Channels:   2,
	}
	for i := range pcm.Samples {
		pcm.Samples[i] = float32(math.Sin(float64(i) * 0.1))
	}

	pAud, err := New(execMel, Audio(SampleRate(16000), AutoMel()), Scores(TopK(1)))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(pAud.Describe(), "rate=16000Hz(explicit) mode=automel(64)") {
		t.Fatalf("unexpected Audio Describe: %q", pAud.Describe())
	}
	resAud, err := pAud.Run(ctx, pcm)
	if err != nil || len(resAud) != 1 || resAud[0].Index != 1 {
		t.Fatalf("Audio pipeline failed: %+v err=%v", resAud, err)
	}
	if len(audioBuf) != 64 {
		t.Fatalf("mel input len = %d, want 64", len(audioBuf))
	}

	// AudioSamples raw passthrough + zero-padding on short input.
	execRawAudio := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "wav", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 8}}}},
			outputs: []litert.TensorSpec{{Name: "emb", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3}}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			audioBuf = slices.Clone(inBufs[0].f32)
			copy(outBufs[0].f32, []float32{3, 4, 0})
			return nil
		},
	}
	pSamples, err := New(execRawAudio, AudioSamples(), Embedding(L2Normalize()))
	if err != nil {
		t.Fatal(err)
	}
	emb, err := pSamples.Run(ctx, []float32{0.5, -0.5, 0.25})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(audioBuf, []float32{0.5, -0.5, 0.25, 0, 0, 0, 0, 0}) {
		t.Fatalf("zero-padded audio = %v", audioBuf)
	}
	if math.Abs(float64(emb[0]-0.6)) > 1e-5 || math.Abs(float64(emb[1]-0.8)) > 1e-5 {
		t.Fatalf("L2Normalized embedding = %v, want [0.6, 0.8, 0]", emb)
	}

	// Vector[T] typed check and length validation + quantized Embedding.
	execVec := &fakeExecutor{
		sig: &sigInfo{
			inputs:  []litert.TensorSpec{{Name: "ids", Type: litert.TensorType{ElementType: litert.ElementInt32, Shape: tensor.Shape{1, 3}}}},
			outputs: []litert.TensorSpec{{Name: "emb", Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 2}}, Quantization: litert.Quantization{Type: litert.QuantPerTensor, Scale: 0.5, ZeroPoint: 10}}},
		},
		invoke: func(_ context.Context, inBufs, outBufs []*memBuf) error {
			copy(outBufs[0].u8, []uint8{10 + uint8(inBufs[0].i32[0]), 10 + uint8(inBufs[0].i32[1])})
			return nil
		},
	}
	if _, vErr := New(execVec, Vector[float32](), Embedding()); vErr == nil {
		t.Fatal("expected Vector[float32] dtype mismatch error on int32 tensor")
	}
	pVec, err := New(execVec, Vector[int32](), Embedding())
	if err != nil {
		t.Fatal(err)
	}
	if _, rErr := pVec.Run(ctx, []int32{1, 2}); rErr == nil {
		t.Fatal("expected length mismatch error")
	}
	qEmb, err := pVec.Run(ctx, []int32{6, 8, 0})
	if err != nil || qEmb[0] != 3.0 || qEmb[1] != 4.0 {
		t.Fatalf("quantized embedding = %v, err=%v", qEmb, err)
	}

	// Custom Input/Output with SetLetterbox & Letterbox round-trip and callback validation.
	if _, cErr := New(execVec, Input[int](nil), Output(func(*Result) (int, error) { return 0, nil })); cErr == nil {
		t.Fatal("expected nil custom Input error")
	}
	if _, cErr := New(execVec, Vector[int32](), Output[int](nil)); cErr == nil {
		t.Fatal("expected nil custom Output error")
	}
	pCustom, err := New(execVec,
		Input(func(bufs *InputBuffers, v []int32) error {
			if bufs.NumBuffers() != 1 || bufs.Buffer(99) != nil || bufs.BufferByName("missing") != nil {
				return errors.New("unexpected InputBuffers state")
			}
			bufs.SetLetterbox(vision.LetterboxInfo{SrcWidth: 100, DstWidth: 50, Scale: 0.5})
			_ = v
			return nil
		}),
		Output(func(res *Result) (vision.LetterboxInfo, error) {
			if res.NumBuffers() != 1 || res.Buffer(-1) != nil || res.BufferByName("missing") != nil {
				return vision.LetterboxInfo{}, errors.New("unexpected Result state")
			}
			lb, ok := res.Letterbox()
			if !ok {
				return vision.LetterboxInfo{}, errors.New("expected Letterbox info")
			}
			return lb, nil
		}),
	)
	if err != nil {
		t.Fatal(err)
	}
	lbRes, err := pCustom.Run(ctx, []int32{1})
	if err != nil || lbRes.Scale != 0.5 || lbRes.SrcWidth != 100 {
		t.Fatalf("custom Letterbox round-trip = %+v, err=%v", lbRes, err)
	}
}

func TestPipelineConcurrencyAndOptionsValidation(t *testing.T) {
	ctx := context.Background()

	// Concurrent Run on pool with varying image aspect ratios verifying per-Run letterbox isolation under -race.
	sig := &sigInfo{
		key: "det",
		inputs: []litert.TensorSpec{{
			Name: "img",
			Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 100, 100, 3}},
		}},
		outputs: []litert.TensorSpec{
			{Name: "boxes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 1, 4}}},
			{Name: "classes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 1}}},
			{Name: "scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 1}}},
		},
	}
	pool := newFakePoolExecutor(sig, nil, 4, func(_ context.Context, inBufs, outBufs []*memBuf) error {
		// Box spans center 50% in both axes.
		_ = inBufs
		copy(outBufs[0].f32, []float32{0.25, 0.25, 0.75, 0.75})
		outBufs[1].f32[0] = 0
		outBufs[2].f32[0] = 0.95
		return nil
	})
	pPool, err := New(pool, Image(Resize(vision.ResizeLetterbox)), SSD(Threshold(0.5)))
	if err != nil {
		t.Fatal(err)
	}

	wide := solidImage(200, 100, color.RGBA{R: 255, A: 255}) // Y padded [0.25..0.75] -> unletterboxes Y to [0..1]
	tall := solidImage(100, 200, color.RGBA{B: 255, A: 255}) // X padded [0.25..0.75] -> unletterboxes X to [0..1]

	var wg sync.WaitGroup
	for g := range 8 {
		wg.Go(func() {
			for i := range 10 {
				isWide := (g+i)%2 == 0
				src := tall
				if isWide {
					src = wide
				}
				dets, rErr := pPool.Run(ctx, src)
				if rErr != nil || len(dets) != 1 {
					t.Errorf("worker %d iter %d failed: dets=%+v err=%v", g, i, dets, rErr)
					return
				}
				b := dets[0].Box
				if isWide {
					if math.Abs(float64(b.YMin)) > 1e-4 || math.Abs(float64(b.YMax-1.0)) > 1e-4 {
						t.Errorf("wide box Y leak: %+v", b)
						return
					}
				} else if math.Abs(float64(b.XMin)) > 1e-4 || math.Abs(float64(b.XMax-1.0)) > 1e-4 {
					t.Errorf("tall box X leak: %+v", b)
					return
				}
			}
		})
	}
	wg.Wait()

	// Validation errors in New and Run.
	if _, nErr := New[[]float32, []float32](nil, Vector[float32](), Embedding()); nErr == nil {
		t.Fatal("expected nil executor error")
	}
	if _, nErr := New(&litert.Engine{}, Vector[float32](), Embedding()); !errors.Is(nErr, litert.ErrClosed) {
		t.Fatalf("expected ErrClosed on uninitialized *Engine, got %v", nErr)
	}
	var zeroIn InputSpec[[]float32]
	if _, nErr := New(pool, zeroIn, Embedding()); nErr == nil {
		t.Fatal("expected uninitialized InputSpec error")
	}
	if _, nErr := New(pool, Vector[float32](), OutputSpec[[]float32]{}); nErr == nil {
		t.Fatal("expected uninitialized OutputSpec error")
	}
	if _, nErr := New(pool, Image(), SSD(), WithSignature("a"), WithSignatureIndex(0)); nErr == nil {
		t.Fatal("expected combined signature option error")
	}
	if _, nErr := New(pool, Image(), SSD(), WithSignatureIndex(-1)); nErr == nil {
		t.Fatal("expected negative signature index error")
	}
	cancelCtx, cancel := context.WithCancel(ctx)
	cancel()
	if _, rErr := pPool.Run(cancelCtx, wide); !errors.Is(rErr, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", rErr)
	}
}

func TestSSDPipelineTwoOutputMediaPipe(t *testing.T) {
	ctx := context.Background()
	// Wide 400x200 image letterboxed into 200x200 -> active Y=[0.25, 0.75], X=[0, 1].
	wide := solidImage(400, 200, color.RGBA{R: 120, G: 200, B: 80, A: 255})

	// Case 1: EfficientDet-Lite0 output order [scores, boxes], exp box sizing, raw probabilities.
	execED := &fakeExecutor{
		sig: &sigInfo{
			key: "mp_efficientdet",
			inputs: []litert.TensorSpec{{
				Name: "images",
				Type: litert.TensorType{ElementType: litert.ElementUInt8, Shape: tensor.Shape{1, 200, 200, 3}},
			}},
			outputs: []litert.TensorSpec{
				{Name: "output_1", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3, 3}}},
				{Name: "output_0", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 3, 4}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{
					Name:              "score",
					AssociatedFiles:   []litert.AssociatedFile{{Type: "TENSOR_AXIS_LABELS", Data: []byte("person\nbicycle\ncar\n")}},
					ScoreThresholding: &litert.ScoreThresholding{GlobalThreshold: 0.4},
				},
				{
					Name:    "location",
					Content: &litert.ContentProperties{Type: litert.ContentBoundingBox},
				},
			},
			Detector: &litert.DetectorMetadata{
				Anchors: []litert.FixedAnchor{
					// Anchor 0: centered at (0.5, 0.5) with w=1.0, h=0.5 -> Y=[0.25, 0.75], X=[0, 1].
					{XCenter: 0.5, YCenter: 0.5, Width: 1.0, Height: 0.5},
					// Anchor 1: nearly identical box (should be suppressed by NMS).
					{XCenter: 0.5, YCenter: 0.5, Width: 0.96, Height: 0.5},
					// Anchor 2: below threshold (0.3 < 0.4).
					{XCenter: 0.2, YCenter: 0.5, Width: 0.2, Height: 0.2},
				},
				Decoding: &litert.TensorsDecodingOptions{
					NumClasses:                3,
					NumBoxes:                  3,
					NumCoords:                 4,
					XScale:                    1,
					YScale:                    1,
					WScale:                    1,
					HScale:                    1,
					ApplyExponentialOnBoxSize: true,
					SigmoidScore:              false,
				},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			// output_1 (scores [3, 3]): anchor0=car(0.9), anchor1=car(0.7), anchor2=person(0.3).
			copy(outBufs[0].f32, []float32{
				0.1, 0.05, 0.9,
				0.1, 0.05, 0.7,
				0.3, 0.1, 0.05,
			})
			// output_0 (boxes [3, 4] YXHW): zero deltas keep exact anchor boxes (exp(0)=1).
			copy(outBufs[1].f32, []float32{
				0, 0, 0, 0,
				0, 0, 0, 0,
				0, 0, 0, 0,
			})
			return nil
		},
	}

	pED, err := New(execED, Image(Resize(vision.ResizeLetterbox)), SSD(NMS(0.5)))
	if err != nil {
		t.Fatalf("New 2-output EfficientDet: %v", err)
	}
	if desc := pED.Describe(); !strings.Contains(desc, "anchors=3") || !strings.Contains(desc, "labels=metadata") {
		t.Fatalf("unexpected Describe(): %q", desc)
	}
	detsED, err := pED.Run(ctx, wide)
	if err != nil {
		t.Fatalf("Run 2-output EfficientDet: %v", err)
	}
	if len(detsED) != 1 || detsED[0].Label != "car" || detsED[0].ClassID != 2 {
		t.Fatalf("expected 1 car detection, got %+v", detsED)
	}
	// Active Y=[0.25, 0.75] unletterboxed on 400x200 -> [0, 1].
	if math.Abs(float64(detsED[0].Box.YMin)) > 1e-4 || math.Abs(float64(detsED[0].Box.YMax-1.0)) > 1e-4 ||
		math.Abs(float64(detsED[0].Box.XMin)) > 1e-4 || math.Abs(float64(detsED[0].Box.XMax-1.0)) > 1e-4 {
		t.Fatalf("unexpected unletterboxed box: %+v", detsED[0].Box)
	}

	// Case 2: SSD-MobileNet-V2 order [boxes, scores], 4D GPU shapes, background class 0 skipped,
	// sigmoid_score=true, apply_exponential_on_box_size=false, non-unit scales.
	execMN := &fakeExecutor{
		sig: &sigInfo{
			key: "mp_ssd_mobilenet",
			inputs: []litert.TensorSpec{{
				Name: "inputs",
				Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 200, 200, 3}},
			}},
			outputs: []litert.TensorSpec{
				{Name: "detection_boxes", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 1, 2, 4}}},
				{Name: "detection_scores", Type: litert.TensorType{ElementType: litert.ElementFloat32, Shape: tensor.Shape{1, 1, 2, 3}}},
			},
		},
		meta: &litert.ModelMetadata{
			Outputs: []litert.TensorMetadata{
				{Name: "location", Content: &litert.ContentProperties{Type: litert.ContentBoundingBox}},
				{Name: "score", AssociatedFiles: []litert.AssociatedFile{{Type: "TENSOR_AXIS_LABELS", Data: []byte("background\nperson\ncar\n")}}},
			},
			Detector: &litert.DetectorMetadata{
				Anchors: []litert.FixedAnchor{
					{XCenter: 0.5, YCenter: 0.5, Width: 0.2, Height: 0.2},
					{XCenter: 0.2, YCenter: 0.2, Width: 0.2, Height: 0.2},
				},
				Decoding: &litert.TensorsDecodingOptions{
					NumClasses:                3,
					NumBoxes:                  2,
					NumCoords:                 4,
					XScale:                    10,
					YScale:                    10,
					WScale:                    5,
					HScale:                    5,
					ApplyExponentialOnBoxSize: false,
					SigmoidScore:              true,
				},
			},
		},
		invoke: func(_ context.Context, _ []*memBuf, outBufs []*memBuf) error {
			// Anchor 0: rawY=5 (/10 * 0.2 = +0.1 -> yCenter=0.6), rawX=-5 (-0.1 -> xCenter=0.4),
			// rawH=5 (/5 * 0.2 = 0.2), rawW=10 (/5 * 0.2 = 0.4) -> Y=[0.5,0.7], X=[0.2,0.6].
			// Anchor 1: NaN raw box (skipped gracefully).
			copy(outBufs[0].f32, []float32{
				5, -5, 5, 10,
				float32(math.NaN()), 0, 0, 0,
			})
			// Background logit is huge (+10) on anchor 0 and must be skipped; person logit=+2 -> sigmoid≈0.8808.
			copy(outBufs[1].f32, []float32{
				10.0, 2.0, -3.0,
				10.0, 3.0, -1.0,
			})
			return nil
		},
	}

	pMN, err := New(execMN, Image(Resize(vision.ResizeStretch)), SSD(Threshold(0.8), OutputIndices(0, -1, 1, -1)))
	if err != nil {
		t.Fatalf("New 2-output MobileNet: %v", err)
	}
	detsMN, err := pMN.Run(ctx, wide)
	if err != nil {
		t.Fatalf("Run 2-output MobileNet: %v", err)
	}
	if len(detsMN) != 1 || detsMN[0].Label != "person" || detsMN[0].ClassID != 1 {
		t.Fatalf("expected 1 person detection (skipping background), got %+v", detsMN)
	}
	wantScore := float32(1.0 / (1.0 + math.Exp(-2.0)))
	if math.Abs(float64(detsMN[0].Score-wantScore)) > 1e-4 {
		t.Fatalf("Score = %v, want %v", detsMN[0].Score, wantScore)
	}
	b := detsMN[0].Box
	if math.Abs(float64(b.YMin-0.5)) > 1e-4 || math.Abs(float64(b.YMax-0.7)) > 1e-4 ||
		math.Abs(float64(b.XMin-0.2)) > 1e-4 || math.Abs(float64(b.XMax-0.6)) > 1e-4 {
		t.Fatalf("unexpected decoded linear box: %+v", b)
	}

	// Case 3: Validation failures for 2-output SSD.
	noDetExec := *execED
	noDetExec.meta = &litert.ModelMetadata{Outputs: execED.meta.Outputs}
	if _, err = New(&noDetExec, Image(), SSD()); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument when DETECTOR_METADATA missing, got %v", err)
	}
	if _, err = New(execED, Image(), SSD(OutputIndices(1, 0, 0, -1))); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for classes>=0 on 2-output SSD, got %v", err)
	}
	badScaleExec := *execED
	badMeta := *execED.meta
	badDet := *execED.meta.Detector
	badDec := *execED.meta.Detector.Decoding
	badDec.XScale = 0
	badDet.Decoding = &badDec
	badMeta.Detector = &badDet
	badScaleExec.meta = &badMeta
	if _, err = New(&badScaleExec, Image(), SSD()); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument for zero x_scale, got %v", err)
	}
}
