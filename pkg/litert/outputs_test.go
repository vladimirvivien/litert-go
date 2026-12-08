package litert

import (
	"encoding/binary"
	"errors"
	"runtime"
	"slices"
	"testing"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/jupiterrider/ffi"

	"github.com/vladimirvivien/litert-go/internal/capi"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

func TestOutputsAndExtractors(t *testing.T) {
	f16Vals := []tensor.Float16{tensor.Float16FromFloat32(1.5), tensor.Float16FromFloat32(-2.0)}
	strVals := []string{"cat", "dog"}
	rawBytes := []byte{0x01, 0x02}

	out := newOutputs([]string{"scores", "labels", "raw"}, map[string]outputEntry{
		"scores": {
			value:      f16Vals,
			tensorType: TensorType{ElementType: ElementFloat16, Shape: tensor.Shape{1, 2}},
		},
		"labels": {
			value:      strVals,
			tensorType: TensorType{ElementType: ElementString, Shape: tensor.Shape{2}},
		},
		"raw": {
			value:      rawBytes,
			tensorType: TensorType{ElementType: ElementInt4, Unranked: true},
		},
	})

	if out.Len() != 3 || !slices.Equal(out.Names(), []string{"scores", "labels", "raw"}) {
		t.Fatalf("unexpected Outputs metadata: len=%d names=%v", out.Len(), out.Names())
	}
	if sh, err := out.Shape("scores"); err != nil || !sh.Equal(tensor.Shape{1, 2}) {
		t.Fatalf("Shape(scores) = %v, %v", sh, err)
	}
	if et, err := out.ElementType("labels"); err != nil || et != ElementString {
		t.Fatalf("ElementType(labels) = %v, %v", et, err)
	}
	if v, err := out.Strings("labels"); err != nil || !slices.Equal(v, strVals) {
		t.Fatalf("Strings(labels) = %v, %v", v, err)
	}
	if v, err := out.Bytes("raw"); err != nil || !slices.Equal(v, rawBytes) {
		t.Fatalf("Bytes(raw) = %v, %v", v, err)
	}
	if _, err := out.Any("missing"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}

	gotSlice, err := out.Slice[tensor.Float16]("scores")
	if err != nil || !slices.Equal(gotSlice, f16Vals) {
		t.Fatalf("Outputs.Slice = %v, %v", gotSlice, err)
	}
	if _, wrongType := out.Slice[float32]("scores"); !errors.Is(wrongType, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on dtype mismatch, got %v", wrongType)
	}

	gotTen, err := out.Tensor[string]("labels")
	if err != nil || !gotTen.Shape.Equal(tensor.Shape{2}) || !slices.Equal(gotTen.Data, strVals) {
		t.Fatalf("Outputs.Tensor[string] = %+v, %v", gotTen, err)
	}
	if _, unrankedErr := out.Tensor[uint8]("raw"); !errors.Is(unrankedErr, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on unranked output, got %v", unrankedErr)
	}

	// FirstSlice / FirstTensor reject multi-output or nil Outputs.
	if _, err = out.FirstSlice[tensor.Float16](); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on multi-output FirstSlice, got %v", err)
	}
	var nilOut *Outputs
	if _, err = nilOut.FirstTensor[string](); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument on nil FirstTensor, got %v", err)
	}

	single := newOutputs([]string{"only"}, map[string]outputEntry{
		"only": {
			value:      []float32{3, 4},
			tensorType: TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{1, 2}},
		},
	})
	fs, err := single.FirstSlice[float32]()
	if err != nil || !slices.Equal(fs, []float32{3, 4}) {
		t.Fatalf("FirstSlice = %v, %v", fs, err)
	}
	ft, err := single.FirstTensor[float32]()
	if err != nil || !ft.Shape.Equal(tensor.Shape{1, 2}) || !slices.Equal(ft.Data, []float32{3, 4}) {
		t.Fatalf("FirstTensor = %+v, %v", ft, err)
	}
}

func TestSignatureDiagnosticsValidateAndUnifiedOptions(t *testing.T) {
	sig := &Signature{
		key:   "serving_default",
		index: 0,
		inputs: []TensorSpec{
			{Name: "x", Type: TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{-1, 3}}},
			{Name: "tag", Type: TensorType{ElementType: ElementString, Shape: tensor.Shape{2}}},
		},
		outputs: []TensorSpec{
			{Name: "y", Type: TensorType{ElementType: ElementFloat16, Shape: tensor.Shape{-1, 4}}},
		},
	}

	if got := sig.String(); got != "serving_default(x: f32[?, 3], tag: string[2]) -> (y: f16[?, 4])" {
		t.Fatalf("Signature.String() = %q", got)
	}
	if !slices.Equal(sig.InputNames(), []string{"x", "tag"}) || !slices.Equal(sig.OutputNames(), []string{"y"}) {
		t.Fatalf("InputNames=%v OutputNames=%v", sig.InputNames(), sig.OutputNames())
	}
	if sp, err := sig.Input(0); err != nil || sp.Name != "x" {
		t.Fatalf("sig.Input(0) = %+v, %v", sp, err)
	}
	if _, err := sig.Input(2); !errors.Is(err, ErrIndexOOB) {
		t.Fatalf("sig.Input(2): expected ErrIndexOOB, got %v", err)
	}
	if _, err := sig.Output(1); !errors.Is(err, ErrIndexOOB) {
		t.Fatalf("sig.Output(1): expected ErrIndexOOB, got %v", err)
	}

	// Mutating returned TensorSpecs/Shapes must not corrupt cached Signature metadata.
	gotSpecs := sig.Inputs()
	gotSpecs[0].Type.Shape[0] = 999
	sp0, _ := sig.Input(0)
	sp0.Type.Shape[1] = 888
	sp0Check, _ := sig.Input(0)
	if !sp0Check.Type.Shape.Equal(tensor.Shape{-1, 3}) {
		t.Fatalf("Signature mutated through returned TensorSpec: got %v", sp0Check.Type.Shape)
	}

	// Short/wrong-sized raw bytes on non-u8 static input must fail validation.
	staticSig := &Signature{
		key: "s",
		inputs: []TensorSpec{
			{Name: "f", Type: TensorType{ElementType: ElementFloat32, Shape: tensor.Shape{2, 2}}},
		},
	}
	if err := staticSig.ValidateInputs(Inputs{"f": []byte{1, 2, 3}}); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("ValidateInputs short raw bytes: expected ErrInvalidArgument, got %v", err)
	}
	if err := staticSig.ValidateInputs(Inputs{"f": make([]byte, 16)}); err != nil {
		t.Fatalf("ValidateInputs exact raw bytes: %v", err)
	}

	// Valid dynamic Tensor[float32]{2, 3} + []string{"a", "b"}.
	validTen, _ := tensor.New([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err := sig.ValidateInputs(Inputs{"x": validTen, "tag": []string{"a", "b"}}); err != nil {
		t.Fatalf("ValidateInputs valid: %v", err)
	}

	// Invalid input cases.
	badTen, _ := tensor.New([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	badCases := []struct {
		name string
		in   Inputs
	}{
		{"unknown", Inputs{"x": validTen, "tag": []string{"a", "b"}, "extra": []int32{1}}},
		{"missing", Inputs{"x": validTen}},
		{"wrong_dtype", Inputs{"x": []int32{1, 2, 3}, "tag": []string{"a", "b"}}},
		{"wrong_static_string_len", Inputs{"x": validTen, "tag": []string{"only_one"}}},
		{"wrong_dynamic_inner_dim", Inputs{"x": badTen, "tag": []string{"a", "b"}}},
		{"unsupported_go_type", Inputs{"x": 123, "tag": []string{"a", "b"}}},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			if err := sig.ValidateInputs(tc.in); !errors.Is(err, ErrInvalidArgument) {
				t.Fatalf("ValidateInputs(%s): expected ErrInvalidArgument, got %v", tc.name, err)
			}
		})
	}

	// Polymorphic option dispatch & immutability.
	srcShapes := map[string]tensor.Shape{"x": {2, 3}}
	shOpt := WithInputShapes(srcShapes)
	srcShapes["x"][0] = 999 // must not mutate option state

	var rCfg runConfig
	WithSignature("serving_default").applyRun(&rCfg)
	shOpt.applyRun(&rCfg)
	if !rCfg.sig.hasKey || rCfg.sig.key != "serving_default" || !rCfg.inputShapes["x"].Equal(tensor.Shape{2, 3}) {
		t.Fatalf("unexpected runConfig: %+v", rCfg)
	}

	var rrCfg runnerConfig
	WithSignatureIndex(1).applyRunner(&rrCfg)
	shOpt.applyRunner(&rrCfg)
	if !rrCfg.sig.hasIndex || rrCfg.sig.index != 1 || !rrCfg.inputShapes["x"].Equal(tensor.Shape{2, 3}) {
		t.Fatalf("unexpected runnerConfig: %+v", rrCfg)
	}

	var bCfg bufferConfig
	WithSignature("serving_default").applyBuffer(&bCfg)
	WithShape(4, 3).applyBuffer(&bCfg)
	if !bCfg.sig.hasKey || !bCfg.hasShape || !bCfg.shape.Equal(tensor.Shape{4, 3}) {
		t.Fatalf("unexpected bufferConfig: %+v", bCfg)
	}
}

func TestReadBlockWiseQuantization(t *testing.T) {
	const (
		mainTensor   uintptr = 0x1001
		scalesTensor uintptr = 0x1002
		zpTensor     uintptr = 0x1003
		scalesWeight uintptr = 0x2002
		zpWeight     uintptr = 0x2003
	)

	// Encode two Float16 scales (0.5, 0.25) and two Int8 zero-points (-3, 4).
	scaleBytes := make([]byte, 4)
	binary.LittleEndian.PutUint16(scaleBytes[0:2], tensor.Float16FromFloat32(0.5).Bits())
	binary.LittleEndian.PutUint16(scaleBytes[2:4], tensor.Float16FromFloat32(0.25).Bits())
	zpNeg := int8(-3)
	zpBytes := []byte{byte(zpNeg), 4}

	scaleTypeRaw, err := capi.EncodeRankedTensorType(int32(ElementFloat16), []int32{2})
	if err != nil {
		t.Fatal(err)
	}
	zpTypeRaw, err := capi.EncodeRankedTensorType(int32(ElementInt8), []int32{2})
	if err != nil {
		t.Fatal(err)
	}

	var pin runtime.Pinner
	defer pin.Unpin()
	pin.Pin(&scaleBytes[0])
	pin.Pin(&zpBytes[0])
	pin.Pin(&scaleTypeRaw[0])
	pin.Pin(&zpTypeRaw[0])

	getQTypeCB := purego.NewCallback(func(_ uintptr, out *int32) uintptr {
		*out = int32(QuantBlockWise)
		return 0
	})
	getBWCB := purego.NewCallback(func(_ uintptr, out *capi.RawBlockWiseQuantization) uintptr {
		*out = capi.RawBlockWiseQuantization{
			Scales:     scalesTensor,
			ZeroPoints: zpTensor,
			BlockSize:  32,
		}
		return 0
	})
	getTypeIDCB := purego.NewCallback(func(_ uintptr, out *int32) uintptr {
		*out = 0 // ranked
		return 0
	})
	getRankedCB := purego.NewCallback(func(th uintptr, outPtr unsafe.Pointer) uintptr {
		dst := unsafe.Slice((*byte)(outPtr), capi.RankedTensorTypeSize)
		switch th {
		case scalesTensor:
			copy(dst, scaleTypeRaw)
		case zpTensor:
			copy(dst, zpTypeRaw)
		default:
			return uintptr(StatusErrorInvalidArgument)
		}
		return 0
	})
	getWeightsCB := purego.NewCallback(func(th uintptr, out *uintptr) uintptr {
		switch th {
		case scalesTensor:
			*out = scalesWeight
		case zpTensor:
			*out = zpWeight
		default:
			*out = 0
		}
		return 0
	})
	getWeightsBytesCB := purego.NewCallback(func(wh uintptr, addr *unsafe.Pointer, sz *uint64) uintptr {
		switch wh {
		case scalesWeight:
			*addr = unsafe.Pointer(&scaleBytes[0])
			*sz = uint64(len(scaleBytes))
		case zpWeight:
			*addr = unsafe.Pointer(&zpBytes[0])
			*sz = uint64(len(zpBytes))
		default:
			return uintptr(StatusErrorInvalidArgument)
		}
		return 0
	})

	syms := capi.NewSymbols(func(name string, ret *ffi.Type, args ...*ffi.Type) (ffi.Fun, error) {
		var cif ffi.Cif
		if st := ffi.PrepCif(&cif, ffi.DefaultAbi, uint32(len(args)), ret, args...); st != ffi.OK {
			return ffi.Fun{}, errors.New("PrepCif failed")
		}
		switch name {
		case "LiteRtGetQuantizationTypeId":
			return ffi.Fun{Addr: getQTypeCB, Cif: &cif}, nil
		case "LiteRtGetBlockWiseQuantization":
			return ffi.Fun{Addr: getBWCB, Cif: &cif}, nil
		case "LiteRtGetTensorTypeId":
			return ffi.Fun{Addr: getTypeIDCB, Cif: &cif}, nil
		case "LiteRtGetRankedTensorType":
			return ffi.Fun{Addr: getRankedCB, Cif: &cif}, nil
		case "LiteRtGetTensorWeights":
			return ffi.Fun{Addr: getWeightsCB, Cif: &cif}, nil
		case "LiteRtGetWeightsBytes":
			return ffi.Fun{Addr: getWeightsBytesCB, Cif: &cif}, nil
		default:
			return ffi.Fun{}, errors.New("not stubbed")
		}
	})

	q, err := readQuantization(syms, mainTensor)
	if err != nil {
		t.Fatalf("readQuantization(QuantBlockWise): %v", err)
	}
	if q.Type != QuantBlockWise || q.BlockSize != 32 {
		t.Fatalf("unexpected QuantBlockWise header: %+v", q)
	}
	if !slices.Equal(q.Scales, []float32{0.5, 0.25}) {
		t.Fatalf("QuantBlockWise.Scales = %v, want [0.5 0.25]", q.Scales)
	}
	if !slices.Equal(q.ZeroPoints, []int64{-3, 4}) {
		t.Fatalf("QuantBlockWise.ZeroPoints = %v, want [-3 4]", q.ZeroPoints)
	}
}
