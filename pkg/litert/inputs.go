package litert

import (
	"context"
	"fmt"

	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

type hostBufferProvider interface {
	Buffer() *TensorBuffer
}

func unwrapBufferInput(val any) (*TensorBuffer, bool) {
	switch v := val.(type) {
	case *TensorBuffer:
		return v, true
	case hostBufferProvider:
		return v.Buffer(), true
	default:
		return nil, false
	}
}

type shapeState struct {
	cm             *CompiledModel
	activeShapes   map[int][]tensor.Shape
	activeOutTypes map[int][]TensorType
	dirty          map[int]bool
}

func (s *shapeState) ensureActiveShapes(sig *Signature) []tensor.Shape {
	sigIdx := sig.Index()
	if prev, ok := s.activeShapes[sigIdx]; ok {
		return prev
	}
	probeLive := s.dirty[sigIdx] || (s.cm != nil && s.cm.everResized[sigIdx])
	initShapes := make([]tensor.Shape, len(sig.inputs))
	for i, sp := range sig.inputs {
		if probeLive && s.cm != nil && s.cm.valid() {
			if layout, err := s.cm.InputLayout(sigIdx, i); err == nil && len(layout.Shape) > 0 {
				initShapes[i] = layout.Shape.Clone()
				continue
			}
		}
		initShapes[i] = sp.Type.Shape.Clone()
	}
	if s.activeShapes == nil {
		s.activeShapes = make(map[int][]tensor.Shape)
	}
	s.activeShapes[sigIdx] = initShapes
	return initShapes
}

func (s *shapeState) markDirty(sigIdx int) {
	delete(s.activeShapes, sigIdx)
	delete(s.activeOutTypes, sigIdx)
	if s.dirty == nil {
		s.dirty = make(map[int]bool)
	}
	s.dirty[sigIdx] = true
}

func (s *shapeState) applyInputShapes(sig *Signature, targetShapes []tensor.Shape) error {
	sigIdx := sig.Index()
	for i, dims := range targetShapes {
		if dims.IsDynamic() {
			return &Error{
				Op:       "applyInputShapes",
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("input %d shape %s contains dynamic dimension", i, dims.String()),
			}
		}
		if len(dims) == 0 {
			continue
		}
		if rErr := s.cm.ResizeInputNonStrict(sigIdx, i, dims); rErr != nil {
			s.markDirty(sigIdx)
			return rErr
		}
	}

	outSpecs := sig.outputs
	outTypes := make([]TensorType, len(outSpecs))
	for i, sp := range outSpecs {
		outTypes[i] = cloneTensorType(sp.Type)
	}
	if len(outSpecs) > 0 {
		layouts, lErr := s.cm.OutputLayouts(sigIdx, true)
		if lErr != nil {
			s.markDirty(sigIdx)
			return lErr
		}
		for i := range outSpecs {
			outTypes[i].Shape = layouts[i].Shape
			outTypes[i].HasStrides = layouts[i].HasStrides
			outTypes[i].Strides = layouts[i].Strides
			outTypes[i].Unranked = false
		}
	}
	if s.activeShapes == nil {
		s.activeShapes = make(map[int][]tensor.Shape)
	}
	if s.activeOutTypes == nil {
		s.activeOutTypes = make(map[int][]TensorType)
	}
	s.activeShapes[sigIdx] = cloneShapesSlice(targetShapes)
	s.activeOutTypes[sigIdx] = outTypes
	delete(s.dirty, sigIdx)
	return nil
}

func validateInputShapes(op string, sig *Signature, shapes map[string]tensor.Shape) error {
	for name, dims := range shapes {
		if !sig.hasInput(name) {
			return &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("unknown input tensor %q in WithInputShapes", name),
			}
		}
		if dims.IsDynamic() {
			return &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("WithInputShapes[%q] contains dynamic dimension %s", name, dims.String()),
			}
		}
	}
	return nil
}

func (s *shapeState) resolveTargetShapes(op string, sig *Signature, inputs Inputs, optShapes map[string]tensor.Shape, fallbackShapes []tensor.Shape, allowStickyDynamic bool) ([]tensor.Shape, []tensor.Shape, error) {
	for name := range inputs {
		if !sig.hasInput(name) {
			return nil, nil, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("unknown input tensor %q", name),
			}
		}
	}
	if err := validateInputShapes(op, sig, optShapes); err != nil {
		return nil, nil, err
	}

	prevShapes := s.ensureActiveShapes(sig)
	targetShapes := make([]tensor.Shape, len(sig.inputs))
	for i, sp := range sig.inputs {
		val, ok := inputs[sp.Name]
		if !ok {
			return nil, nil, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("missing input tensor %q", sp.Name),
			}
		}
		valShape, hasValShape, elemCount, vErr := inspectInput(op, sp, val, false)
		if vErr != nil {
			return nil, nil, vErr
		}
		optShape, hasOptShape := optShapes[sp.Name]
		switch {
		case hasOptShape && hasValShape:
			if !valShape.Equal(optShape) {
				return nil, nil, &Error{
					Op:       op,
					Sentinel: ErrInvalidArgument,
					Msg:      fmt.Sprintf("input %q shape %s conflicts with WithInputShapes %s", sp.Name, valShape.String(), optShape.String()),
				}
			}
			targetShapes[i] = optShape
		case hasOptShape:
			targetShapes[i] = optShape
		case hasValShape:
			targetShapes[i] = valShape
		case i < len(fallbackShapes) && !fallbackShapes[i].IsDynamic():
			targetShapes[i] = fallbackShapes[i]
		case allowStickyDynamic && !prevShapes[i].IsDynamic():
			targetShapes[i] = prevShapes[i]
		case !sp.Type.IsDynamic():
			targetShapes[i] = sp.Type.Shape
		default:
			return nil, nil, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("dynamic input %q (%s) requires explicit shape via tensor.Tensor or WithInputShapes", sp.Name, sp.Type.Shape.String()),
			}
		}
		if lenErr := validateInputLen(op, sp, targetShapes[i], val, elemCount); lenErr != nil {
			return nil, nil, lenErr
		}
	}
	return prevShapes, targetShapes, nil
}

func validateInputLen(op string, sp TensorSpec, targetShape tensor.Shape, val any, elemCount int) error {
	if elemCount >= 0 {
		if err := targetShape.ValidateLen(elemCount); err != nil {
			return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
		}
		return nil
	}
	if elemCount == -2 {
		raw := val.([]byte)
		n, err := targetShape.NumElements()
		if err != nil {
			return &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
		}
		if elemBytes, ok := sp.Type.ElementType.ByteSize(); ok {
			want := uint64(n) * uint64(elemBytes)
			if uint64(len(raw)) != want {
				return &Error{
					Op:       op,
					Sentinel: ErrInvalidArgument,
					Msg:      fmt.Sprintf("input %q byte length %d does not match shape %s (%d bytes)", sp.Name, len(raw), targetShape.String(), want),
				}
			}
		}
		return nil
	}
	if tb, isBuf := unwrapBufferInput(val); isBuf {
		if tt, err := tb.TensorType(); err == nil && !tt.Unranked && !tt.Shape.Equal(targetShape) {
			return &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("input %q buffer shape %s does not match target shape %s", sp.Name, tt.Shape.String(), targetShape.String()),
			}
		}
	}
	return nil
}

func (s *shapeState) runOneShot(ctx context.Context, op string, sig *Signature, inputs Inputs, cfg runConfig, fallbackShapes []tensor.Shape, allowStickyDynamic bool) (*Outputs, error) {
	if cfg.runOpts != nil && !cfg.runOpts.valid() {
		return nil, ErrClosed
	}
	prevShapes, targetShapes, err := s.resolveTargetShapes(op, sig, inputs, cfg.inputShapes, fallbackShapes, allowStickyDynamic)
	if err != nil {
		return nil, err
	}
	sigIdx := sig.Index()
	if !shapesSliceEqual(prevShapes, targetShapes) || s.dirty[sigIdx] {
		if rErr := s.applyInputShapes(sig, targetShapes); rErr != nil {
			return nil, rErr
		}
	}

	inSpecs := sig.inputs
	outSpecs := sig.outputs
	owned := make([]*TensorBuffer, 0, len(inSpecs)+len(outSpecs))
	defer func() { closeBuffers(owned) }()

	inBufs := make([]*TensorBuffer, len(inSpecs))
	for i, sp := range inSpecs {
		val := inputs[sp.Name]
		if tb, isBuf := unwrapBufferInput(val); isBuf {
			inBufs[i] = tb
			continue
		}
		if strs, isStrs := extractStringSlice(val); isStrs && sp.Type.ElementType == ElementString {
			total, sizeErr := EncodedStringTensorSize(strs)
			if sizeErr != nil {
				return nil, sizeErr
			}
			aligned := AllocAlignedBytes(total)
			if _, encErr := EncodeStringTensorInto(aligned, strs); encErr != nil {
				return nil, encErr
			}
			tt := TensorType{ElementType: ElementString, Shape: targetShapes[i].Clone()}
			hb, hbErr := newHostBufferWithSymbols(s.cm.syms, tt, aligned)
			if hbErr != nil {
				return nil, hbErr
			}
			owned = append(owned, hb)
			inBufs[i] = hb
			continue
		}
		tt := TensorType{ElementType: sp.Type.ElementType, Shape: targetShapes[i]}
		b, createErr := s.cm.createBufferFromRequirements(
			s.cm.syms.GetCompiledModelInputBufferRequirements,
			"LiteRtGetCompiledModelInputBufferRequirements",
			sigIdx, i, tt,
		)
		if createErr != nil {
			return nil, createErr
		}
		owned = append(owned, b)
		if wErr := writeNamedInput(op, b, sp.Name, val); wErr != nil {
			return nil, wErr
		}
		inBufs[i] = b
	}

	outBufs, createErr := s.cm.CreateOutputBuffers(sigIdx)
	if createErr != nil {
		return nil, createErr
	}
	owned = append(owned, outBufs...)

	var runErr error
	if cfg.runOpts != nil {
		runErr = s.cm.RunWithOptions(ctx, sigIdx, inBufs, outBufs, cfg.runOpts)
	} else {
		runErr = s.cm.Run(ctx, sigIdx, inBufs, outBufs)
	}
	if runErr != nil {
		return nil, runErr
	}
	return readOutputsFromBuffers(s.cm, sigIdx, outBufs, outSpecs, s.activeOutTypes[sigIdx])
}

func readOutputsFromBuffers(cm *CompiledModel, sigIdx int, outBufs []*TensorBuffer, outSpecs []TensorSpec, activeOut []TensorType) (*Outputs, error) {
	names := make([]string, len(outSpecs))
	entries := make(map[string]outputEntry, len(outSpecs))
	var liveLayouts []Layout
	queriedLayouts := false

	for i, sp := range outSpecs {
		names[i] = sp.Name
		val, readErr := readTypedOutput(outBufs[i], sp)
		if readErr != nil {
			return nil, readErr
		}
		var resolvedType TensorType
		if bufType, ttErr := outBufs[i].TensorType(); ttErr == nil && !bufType.IsDynamic() {
			resolvedType = bufType
		} else if i < len(activeOut) && !activeOut[i].IsDynamic() {
			resolvedType = cloneTensorType(activeOut[i])
		} else {
			if !queriedLayouts && cm != nil && cm.valid() {
				queriedLayouts = true
				liveLayouts, _ = cm.OutputLayouts(sigIdx, false)
			}
			if i < len(liveLayouts) && !liveLayouts[i].Shape.IsDynamic() {
				resolvedType = cloneTensorType(sp.Type)
				resolvedType.Shape = liveLayouts[i].Shape
				resolvedType.HasStrides = liveLayouts[i].HasStrides
				resolvedType.Strides = liveLayouts[i].Strides
				resolvedType.Unranked = false
			} else {
				resolvedType = cloneTensorType(sp.Type)
			}
		}
		entries[sp.Name] = outputEntry{
			value:      val,
			tensorType: resolvedType,
		}
	}
	return newOutputs(names, entries), nil
}

func shapesSliceEqual(a, b []tensor.Shape) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !a[i].Equal(b[i]) {
			return false
		}
	}
	return true
}

func cloneShapesSlice(in []tensor.Shape) []tensor.Shape {
	out := make([]tensor.Shape, len(in))
	for i, s := range in {
		out[i] = s.Clone()
	}
	return out
}

func extractStringSlice(val any) ([]string, bool) {
	switch v := val.(type) {
	case []string:
		return v, true
	case tensor.Tensor[string]:
		return v.Data, true
	default:
		return nil, false
	}
}

func closeBuffers(bufs []*TensorBuffer) {
	for _, b := range bufs {
		_ = b.Close()
	}
}

func inspectTypedSlice[T Element](op string, sp TensorSpec, data []T, strictStatic bool) (tensor.Shape, bool, int, error) {
	gotElem := elementTypeOf[T]()
	if sp.Type.ElementType != gotElem {
		return nil, false, 0, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input %q expects %s, got []%s", sp.Name, sp.Type.ElementType, gotElem),
		}
	}
	if strictStatic && !sp.Type.IsDynamic() {
		if err := sp.Type.Shape.ValidateLen(len(data)); err != nil {
			return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
		}
	}
	return nil, false, len(data), nil
}

func inspectShapedTensor[T tensor.Element](op string, sp TensorSpec, ten tensor.Tensor[T], gotElem ElementType, strictStatic bool) (tensor.Shape, bool, int, error) {
	if sp.Type.ElementType != gotElem {
		return nil, false, 0, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("input %q expects %s, got Tensor[%s]", sp.Name, sp.Type.ElementType, gotElem),
		}
	}
	if err := ten.Shape.ValidateLen(len(ten.Data)); err != nil {
		return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
	}
	if strictStatic && !sp.Type.Unranked {
		if err := ten.Shape.Match(sp.Type.Shape...); err != nil {
			return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
		}
	}
	return ten.Shape, true, -1, nil
}

func inspectInput(op string, sp TensorSpec, val any, strictStatic bool) (tensor.Shape, bool, int, error) {
	if tb, isBuf := unwrapBufferInput(val); isBuf {
		if !tb.valid() {
			return nil, false, 0, ErrClosed
		}
		tt, err := tb.TensorType()
		if err != nil {
			return nil, false, 0, err
		}
		if sp.Type.ElementType != ElementNone && tt.ElementType != sp.Type.ElementType {
			return nil, false, 0, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("input %q buffer expects %s, got %s", sp.Name, sp.Type.ElementType, tt.ElementType),
			}
		}
		if strictStatic && !sp.Type.Unranked && !tt.Unranked {
			if err := tt.Shape.Match(sp.Type.Shape...); err != nil {
				return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
			}
		}
		return tt.Shape, !tt.Unranked, -1, nil
	}
	switch v := val.(type) {
	case []byte:
		if sp.Type.ElementType == ElementUInt8 {
			if strictStatic && !sp.Type.IsDynamic() {
				if err := sp.Type.Shape.ValidateLen(len(v)); err != nil {
					return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
				}
			}
			return nil, false, len(v), nil
		}
		if strictStatic && !sp.Type.IsDynamic() {
			if wantBytes, ok := sp.Type.ByteSize(); ok && uint64(len(v)) != wantBytes {
				return nil, false, 0, &Error{
					Op:       op,
					Sentinel: ErrInvalidArgument,
					Msg:      fmt.Sprintf("input %q byte length %d does not match expected %d", sp.Name, len(v), wantBytes),
				}
			}
		}
		return nil, false, -2, nil
	case []float32:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []float64:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []tensor.Float16:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []tensor.BFloat16:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []int8:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []int16:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []uint16:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []int32:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []uint32:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []int64:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []uint64:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []bool:
		return inspectTypedSlice(op, sp, v, strictStatic)
	case []string:
		if sp.Type.ElementType != ElementString {
			return nil, false, 0, &Error{
				Op:       op,
				Sentinel: ErrInvalidArgument,
				Msg:      fmt.Sprintf("input %q expects %s, got []string", sp.Name, sp.Type.ElementType),
			}
		}
		if strictStatic && !sp.Type.IsDynamic() {
			if err := sp.Type.Shape.ValidateLen(len(v)); err != nil {
				return nil, false, 0, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: fmt.Sprintf("input %q: %v", sp.Name, err)}
			}
		}
		return nil, false, len(v), nil
	case tensor.Tensor[float32]:
		return inspectShapedTensor(op, sp, v, ElementFloat32, strictStatic)
	case tensor.Tensor[float64]:
		return inspectShapedTensor(op, sp, v, ElementFloat64, strictStatic)
	case tensor.Tensor[tensor.Float16]:
		return inspectShapedTensor(op, sp, v, ElementFloat16, strictStatic)
	case tensor.Tensor[tensor.BFloat16]:
		return inspectShapedTensor(op, sp, v, ElementBFloat16, strictStatic)
	case tensor.Tensor[int8]:
		return inspectShapedTensor(op, sp, v, ElementInt8, strictStatic)
	case tensor.Tensor[uint8]:
		return inspectShapedTensor(op, sp, v, ElementUInt8, strictStatic)
	case tensor.Tensor[int16]:
		return inspectShapedTensor(op, sp, v, ElementInt16, strictStatic)
	case tensor.Tensor[uint16]:
		return inspectShapedTensor(op, sp, v, ElementUInt16, strictStatic)
	case tensor.Tensor[int32]:
		return inspectShapedTensor(op, sp, v, ElementInt32, strictStatic)
	case tensor.Tensor[uint32]:
		return inspectShapedTensor(op, sp, v, ElementUInt32, strictStatic)
	case tensor.Tensor[int64]:
		return inspectShapedTensor(op, sp, v, ElementInt64, strictStatic)
	case tensor.Tensor[uint64]:
		return inspectShapedTensor(op, sp, v, ElementUInt64, strictStatic)
	case tensor.Tensor[bool]:
		return inspectShapedTensor(op, sp, v, ElementBool, strictStatic)
	case tensor.Tensor[string]:
		return inspectShapedTensor(op, sp, v, ElementString, strictStatic)
	default:
		return nil, false, 0, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("unsupported input type %T for %q", val, sp.Name),
		}
	}
}

func writeNamedInput(op string, buf *TensorBuffer, name string, val any) error {
	switch v := val.(type) {
	case []float32:
		return buf.WriteSlice(v)
	case []float64:
		return buf.WriteSlice(v)
	case []tensor.Float16:
		return buf.WriteSlice(v)
	case []tensor.BFloat16:
		return buf.WriteSlice(v)
	case []uint8:
		return buf.WriteBytes(v)
	case []int8:
		return buf.WriteSlice(v)
	case []int16:
		return buf.WriteSlice(v)
	case []uint16:
		return buf.WriteSlice(v)
	case []int32:
		return buf.WriteSlice(v)
	case []uint32:
		return buf.WriteSlice(v)
	case []int64:
		return buf.WriteSlice(v)
	case []uint64:
		return buf.WriteSlice(v)
	case []bool:
		return buf.WriteSlice(v)
	case tensor.Tensor[float32]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[float64]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[tensor.Float16]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[tensor.BFloat16]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[uint8]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[int8]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[int16]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[uint16]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[int32]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[uint32]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[int64]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[uint64]:
		return buf.WriteSlice(v.Data)
	case tensor.Tensor[bool]:
		return buf.WriteSlice(v.Data)
	default:
		return &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("unsupported input type %T for %q", val, name),
		}
	}
}

func readTypedOutput(buf *TensorBuffer, sp TensorSpec) (any, error) {
	switch sp.Type.ElementType {
	case ElementFloat32:
		return buf.ReadSlice[float32]()
	case ElementFloat64:
		return buf.ReadSlice[float64]()
	case ElementFloat16:
		return buf.ReadSlice[tensor.Float16]()
	case ElementBFloat16:
		return buf.ReadSlice[tensor.BFloat16]()
	case ElementUInt8:
		return buf.ReadSlice[uint8]()
	case ElementInt8:
		return buf.ReadSlice[int8]()
	case ElementInt16:
		return buf.ReadSlice[int16]()
	case ElementUInt16:
		return buf.ReadSlice[uint16]()
	case ElementInt32:
		return buf.ReadSlice[int32]()
	case ElementUInt32:
		return buf.ReadSlice[uint32]()
	case ElementInt64:
		return buf.ReadSlice[int64]()
	case ElementUInt64:
		return buf.ReadSlice[uint64]()
	case ElementBool:
		return buf.ReadSlice[bool]()
	case ElementString:
		return buf.ReadStrings()
	default:
		return buf.ReadAllBytes()
	}
}
