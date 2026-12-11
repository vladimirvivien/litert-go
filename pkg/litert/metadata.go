package litert

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

const (
	metadataKey            = "TFLITE_METADATA"
	metadataFileIdentifier = "M001"
	detectorMetadataName   = "DETECTOR_METADATA"
	detectorFileIdentifier = "V001"
	maxAssociatedFileBytes = 256 << 20 // 256 MiB per-entry cap
	maxFlatBufferDepth     = 16
)

// AssociatedFile describes an auxiliary file packed inside a .tflite model's
// trailing ZIP archive (such as label maps, vocabularies, or index files).
type AssociatedFile struct {
	Name        string
	Description string
	Type        string // e.g. "TENSOR_AXIS_LABELS", "TENSOR_VALUE_LABELS", "VOCABULARY"
	Locale      string
	Data        []byte // populated when extracted from the .tflite ZIP trailer
}

// NormalizationStats holds per-channel preprocessing mean and standard deviation
// parameters read from NormalizationOptions inside TFLITE_METADATA.
type NormalizationStats struct {
	Mean []float32
	Std  []float32
}

// ColorSpaceType identifies the color encoding expected by an image tensor.
type ColorSpaceType uint8

const (
	ColorSpaceUnknown   ColorSpaceType = 0
	ColorSpaceRGB       ColorSpaceType = 1
	ColorSpaceGrayscale ColorSpaceType = 2
)

// String returns the schema name for ColorSpaceType.
func (c ColorSpaceType) String() string {
	switch c {
	case ColorSpaceUnknown:
		return "UNKNOWN"
	case ColorSpaceRGB:
		return "RGB"
	case ColorSpaceGrayscale:
		return "GRAYSCALE"
	default:
		return fmt.Sprintf("ColorSpaceType(%d)", c)
	}
}

// ImageSize holds nominal spatial dimensions from ImageProperties.DefaultSize.
type ImageSize struct {
	Width  uint32
	Height uint32
}

// ImageProperties describes image tensor semantics inside TFLITE_METADATA.
type ImageProperties struct {
	ColorSpace  ColorSpaceType
	DefaultSize *ImageSize
}

// BoundingBoxType identifies how bounding box coordinates are encoded.
type BoundingBoxType uint8

const (
	BoundingBoxUnknown    BoundingBoxType = 0
	BoundingBoxBoundaries BoundingBoxType = 1
	BoundingBoxUpperLeft  BoundingBoxType = 2
	BoundingBoxCenter     BoundingBoxType = 3
)

// String returns the schema name for BoundingBoxType.
func (b BoundingBoxType) String() string {
	switch b {
	case BoundingBoxUnknown:
		return "UNKNOWN"
	case BoundingBoxBoundaries:
		return "BOUNDARIES"
	case BoundingBoxUpperLeft:
		return "UPPER_LEFT"
	case BoundingBoxCenter:
		return "CENTER"
	default:
		return fmt.Sprintf("BoundingBoxType(%d)", b)
	}
}

// CoordinateType identifies whether coordinates are normalized ratios or pixels.
type CoordinateType uint8

const (
	CoordinateRatio CoordinateType = 0
	CoordinatePixel CoordinateType = 1
)

// String returns the schema name for CoordinateType.
func (c CoordinateType) String() string {
	switch c {
	case CoordinateRatio:
		return "RATIO"
	case CoordinatePixel:
		return "PIXEL"
	default:
		return fmt.Sprintf("CoordinateType(%d)", c)
	}
}

// BoundingBoxProperties describes box element ordering and coordinate scaling.
type BoundingBoxProperties struct {
	Index          []uint32
	Type           BoundingBoxType
	CoordinateType CoordinateType
}

// AudioProperties describes expected audio sample rate and channel count.
type AudioProperties struct {
	SampleRate uint32
	Channels   uint32
}

// ContentType identifies the semantic union member of ContentProperties.
type ContentType uint8

const (
	ContentNone        ContentType = 0
	ContentFeature     ContentType = 1
	ContentImage       ContentType = 2
	ContentBoundingBox ContentType = 3
	ContentAudio       ContentType = 4
)

// String returns the schema name for ContentType.
func (c ContentType) String() string {
	switch c {
	case ContentNone:
		return "NONE"
	case ContentFeature:
		return "FEATURE"
	case ContentImage:
		return "IMAGE"
	case ContentBoundingBox:
		return "BOUNDING_BOX"
	case ContentAudio:
		return "AUDIO"
	default:
		return fmt.Sprintf("ContentType(%d)", c)
	}
}

// ContentProperties describes semantic tensor content parsed from Content.
type ContentProperties struct {
	Type        ContentType
	Image       *ImageProperties
	BoundingBox *BoundingBoxProperties
	Audio       *AudioProperties
}

// ScoreThresholding holds a recommended minimum confidence score threshold
// parsed from ScoreThresholdingOptions inside TFLITE_METADATA.
type ScoreThresholding struct {
	GlobalThreshold float32
}

// TensorMetadata holds semantic metadata extracted for an input or output tensor.
type TensorMetadata struct {
	Name              string
	Description       string
	Content           *ContentProperties
	Normalization     *NormalizationStats
	ScoreThresholding *ScoreThresholding
	AssociatedFiles   []AssociatedFile
}

// CustomMetadata holds a named binary payload from SubGraphMetadata.custom_metadata.
type CustomMetadata struct {
	Name string
	Data []byte
}

// FixedAnchor holds normalized center coordinates and dimensions for one SSD anchor.
type FixedAnchor struct {
	XCenter float32
	YCenter float32
	Width   float32
	Height  float32
}

// TensorsDecodingOptions holds raw SSD anchor-box and score decoding parameters
// from MediaPipe's DETECTOR_METADATA ("V001") schema.
type TensorsDecodingOptions struct {
	NumClasses                int32
	NumBoxes                  int32
	NumCoords                 int32
	KeypointCoordOffset       int32
	NumKeypoints              int32
	NumValuesPerKeypoint      int32
	XScale                    float32
	YScale                    float32
	WScale                    float32
	HScale                    float32
	ApplyExponentialOnBoxSize bool
	SigmoidScore              bool
}

// DetectorMetadata holds parsed MediaPipe ObjectDetectorOptions from
// SubGraphMetadata.custom_metadata ("DETECTOR_METADATA", identifier "V001").
type DetectorMetadata struct {
	MinParserVer string
	Anchors      []FixedAnchor
	Decoding     *TensorsDecodingOptions
}

// ModelMetadata holds parsed TFLite model metadata from "TFLITE_METADATA" along
// with any hydrated associated files present in the .tflite ZIP trailer.
type ModelMetadata struct {
	Name            string
	Description     string
	Version         string
	Author          string
	License         string
	MinParserVer    string
	Inputs          []TensorMetadata
	Outputs         []TensorMetadata
	AssociatedFiles []AssociatedFile
	CustomMetadata  []CustomMetadata
	Detector        *DetectorMetadata
}

// OutputLabels returns trimmed lines from the first hydrated label file
// ("TENSOR_AXIS_LABELS" or "TENSOR_VALUE_LABELS") attached to output index.
func (m *ModelMetadata) OutputLabels(index int) ([]string, bool) {
	if m == nil || index < 0 || index >= len(m.Outputs) {
		return nil, false
	}
	return firstHydratedLabels(m.Outputs[index].AssociatedFiles)
}

// Labels returns trimmed lines from the first hydrated label file
// ("TENSOR_AXIS_LABELS" or "TENSOR_VALUE_LABELS") on model outputs or
// top-level associated files.
func (m *ModelMetadata) Labels() ([]string, bool) {
	if m == nil {
		return nil, false
	}
	for i := range m.Outputs {
		if labels, ok := m.OutputLabels(i); ok {
			return labels, true
		}
	}
	return firstHydratedLabels(m.AssociatedFiles)
}

// AssociatedFileByType returns the first AssociatedFile matching fileType across
// outputs, inputs, and top-level/subgraph associated files.
func (m *ModelMetadata) AssociatedFileByType(fileType string) (AssociatedFile, bool) {
	if m == nil || fileType == "" {
		return AssociatedFile{}, false
	}
	for _, out := range m.Outputs {
		if af, ok := findAssocByType(out.AssociatedFiles, fileType); ok {
			return af, true
		}
	}
	for _, in := range m.Inputs {
		if af, ok := findAssocByType(in.AssociatedFiles, fileType); ok {
			return af, true
		}
	}
	return findAssocByType(m.AssociatedFiles, fileType)
}

// InputNormalization returns per-channel normalization stats for input index.
func (m *ModelMetadata) InputNormalization(index int) (*NormalizationStats, bool) {
	if m == nil || index < 0 || index >= len(m.Inputs) || m.Inputs[index].Normalization == nil {
		return nil, false
	}
	return m.Inputs[index].Normalization, true
}

func firstHydratedLabels(files []AssociatedFile) ([]string, bool) {
	for _, af := range files {
		if !isLabelFileType(af.Type) || len(af.Data) == 0 {
			continue
		}
		return parseTrimmedLabelLines(af.Data), true
	}
	return nil, false
}

func findAssocByType(files []AssociatedFile, fileType string) (AssociatedFile, bool) {
	for _, af := range files {
		if af.Type == fileType {
			return af, true
		}
	}
	return AssociatedFile{}, false
}

func isLabelFileType(fileType string) bool {
	return fileType == "TENSOR_AXIS_LABELS" || fileType == "TENSOR_VALUE_LABELS"
}

// ReadAssociatedFiles extracts all embedded associated files from the trailing
// ZIP archive appended to the .tflite file at path. Missing ZIP trailers
// return an error matching ErrNotFound.
func ReadAssociatedFiles(path string) (map[string][]byte, error) {
	if path == "" {
		return nil, &Error{Op: "ReadAssociatedFiles", Sentinel: ErrInvalidArgument, Msg: "empty model path"}
	}
	f, err := os.Open(path)
	if err != nil {
		sentinel := ErrFileIO
		if errors.Is(err, os.ErrNotExist) {
			sentinel = ErrNotFound
		}
		return nil, &Error{Op: "ReadAssociatedFiles", Sentinel: sentinel, Cause: err}
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return nil, &Error{Op: "ReadAssociatedFiles", Sentinel: ErrFileIO, Cause: err}
	}
	return readAssociatedFilesFromReaderAt(f, info.Size(), "ReadAssociatedFiles")
}

// ReadAssociatedFilesBytes extracts all embedded associated files from an
// in-memory .tflite byte slice. Missing ZIP trailers return an error matching
// ErrNotFound.
func ReadAssociatedFilesBytes(modelData []byte) (map[string][]byte, error) {
	if len(modelData) == 0 {
		return nil, &Error{Op: "ReadAssociatedFilesBytes", Sentinel: ErrInvalidArgument, Msg: "empty model buffer"}
	}
	return readAssociatedFilesFromReaderAt(bytes.NewReader(modelData), int64(len(modelData)), "ReadAssociatedFilesBytes")
}

// ReadLabels reads labelFileName from the trailing ZIP archive of the .tflite
// file at modelPath and splits it into newline-delimited labels.
func ReadLabels(modelPath, labelFileName string) ([]string, error) {
	if modelPath == "" {
		return nil, &Error{Op: "ReadLabels", Sentinel: ErrInvalidArgument, Msg: "empty model path"}
	}
	if labelFileName == "" {
		return nil, &Error{Op: "ReadLabels", Sentinel: ErrInvalidArgument, Msg: "empty label file name"}
	}
	f, err := os.Open(modelPath)
	if err != nil {
		sentinel := ErrFileIO
		if errors.Is(err, os.ErrNotExist) {
			sentinel = ErrNotFound
		}
		return nil, &Error{Op: "ReadLabels", Sentinel: sentinel, Cause: err}
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return nil, &Error{Op: "ReadLabels", Sentinel: ErrFileIO, Cause: err}
	}
	data, err := readAssociatedFileFromReaderAt(f, info.Size(), labelFileName, "ReadLabels")
	if err != nil {
		return nil, err
	}
	return parseTrimmedLabelLines(data), nil
}

// AssociatedFile extracts an embedded associated file named name from m's
// .tflite ZIP trailer. Returns ErrNotFound if no trailer or matching file is
// present, or ErrUnsupported if m was loaded without a file path or backing
// buffer.
func (m *Model) AssociatedFile(name string) ([]byte, error) {
	if !m.valid() {
		return nil, ErrClosed
	}
	if name == "" {
		return nil, &Error{Op: "Model.AssociatedFile", Sentinel: ErrInvalidArgument, Msg: "empty associated file name"}
	}
	if len(m.backing) > 0 {
		return readAssociatedFileFromReaderAt(bytes.NewReader(m.backing), int64(len(m.backing)), name, "Model.AssociatedFile")
	}
	if m.sourcePath != "" {
		f, err := os.Open(m.sourcePath)
		if err != nil {
			sentinel := ErrFileIO
			if errors.Is(err, os.ErrNotExist) {
				sentinel = ErrNotFound
			}
			return nil, &Error{Op: "Model.AssociatedFile", Sentinel: sentinel, Cause: err}
		}
		defer func() { _ = f.Close() }()

		info, err := f.Stat()
		if err != nil {
			return nil, &Error{Op: "Model.AssociatedFile", Sentinel: ErrFileIO, Cause: err}
		}
		return readAssociatedFileFromReaderAt(f, info.Size(), name, "Model.AssociatedFile")
	}
	return nil, &Error{
		Op:       "Model.AssociatedFile",
		Sentinel: ErrUnsupported,
		Msg:      "model was not opened from a file path or backing buffer",
	}
}

// ParsedMetadata reads and parses m's embedded "TFLITE_METADATA" FlatBuffer
// and populates AssociatedFile.Data entries from m's ZIP trailer when present.
func (m *Model) ParsedMetadata() (*ModelMetadata, error) {
	if !m.valid() {
		return nil, ErrClosed
	}
	raw, err := m.Metadata(metadataKey)
	if err != nil {
		return nil, err
	}
	meta, err := ParseModelMetadata(raw)
	if err != nil {
		return nil, err
	}
	if !metadataHasAssociatedFiles(meta) || (len(m.backing) == 0 && m.sourcePath == "") {
		return meta, nil
	}

	var files map[string][]byte
	if len(m.backing) > 0 {
		files, err = ReadAssociatedFilesBytes(m.backing)
	} else {
		files, err = ReadAssociatedFiles(m.sourcePath)
	}
	if err != nil {
		if errors.Is(err, ErrNotFound) {
			return meta, nil
		}
		return nil, err
	}
	hydrateAssociatedFiles(meta, files)
	return meta, nil
}

// AssociatedFile extracts an embedded associated file named name from e's
// underlying .tflite model.
func (e *Engine) AssociatedFile(name string) ([]byte, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.model.AssociatedFile(name)
}

// ParsedMetadata reads and parses the embedded "TFLITE_METADATA" FlatBuffer
// from e's underlying model.
func (e *Engine) ParsedMetadata() (*ModelMetadata, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.model.ParsedMetadata()
}

// Labels returns trimmed label lines from m's embedded "TFLITE_METADATA" label
// associated files ("TENSOR_AXIS_LABELS" or "TENSOR_VALUE_LABELS"), returning
// ErrNotFound when no metadata or label file is present.
func (m *Model) Labels() ([]string, error) {
	if !m.valid() {
		return nil, ErrClosed
	}
	meta, err := m.ParsedMetadata()
	if err != nil {
		return nil, err
	}
	if labels, ok := meta.Labels(); ok {
		return labels, nil
	}
	// ParsedMetadata already hydrated all ZIP trailer entries when m.backing or
	// m.sourcePath is present; avoid re-opening the ZIP archive on miss.
	return nil, &Error{
		Op:       "Model.Labels",
		Sentinel: ErrNotFound,
		Msg:      "no embedded label file found in model metadata",
	}
}

// Labels returns trimmed label lines from e's embedded "TFLITE_METADATA" label
// associated files ("TENSOR_AXIS_LABELS" or "TENSOR_VALUE_LABELS"), returning
// ErrNotFound when no metadata or label file is present.
func (e *Engine) Labels() ([]string, error) {
	if !e.valid() {
		return nil, ErrClosed
	}
	return e.model.Labels()
}

func readAssociatedFilesFromReaderAt(r io.ReaderAt, size int64, op string) (map[string][]byte, error) {
	zr, err := openZipReader(r, size, op)
	if err != nil {
		return nil, err
	}
	out := make(map[string][]byte, len(zr.File))
	for _, zf := range zr.File {
		if zf.FileInfo().IsDir() {
			continue
		}
		data, rErr := readZipEntry(zf, op)
		if rErr != nil {
			return nil, rErr
		}
		out[zf.Name] = data
	}
	return out, nil
}

func readAssociatedFileFromReaderAt(r io.ReaderAt, size int64, name, op string) ([]byte, error) {
	zr, err := openZipReader(r, size, op)
	if err != nil {
		return nil, err
	}
	for _, zf := range zr.File {
		if zf.FileInfo().IsDir() || zf.Name != name {
			continue
		}
		return readZipEntry(zf, op)
	}
	return nil, &Error{
		Op:       op,
		Sentinel: ErrNotFound,
		Msg:      fmt.Sprintf("associated file %q not found", name),
	}
}

func openZipReader(r io.ReaderAt, size int64, op string) (*zip.Reader, error) {
	if size <= 0 {
		return nil, &Error{Op: op, Sentinel: ErrInvalidArgument, Msg: "invalid archive size"}
	}
	zr, err := zip.NewReader(r, size)
	if err != nil {
		if errors.Is(err, zip.ErrFormat) {
			return nil, &Error{
				Op:       op,
				Sentinel: ErrNotFound,
				Msg:      "no embedded associated files archive",
				Cause:    err,
			}
		}
		return nil, &Error{Op: op, Sentinel: ErrFileIO, Cause: err}
	}
	return zr, nil
}

func readZipEntry(zf *zip.File, op string) ([]byte, error) {
	rc, err := zf.Open()
	if err != nil {
		return nil, &Error{Op: op, Sentinel: ErrFileIO, Cause: err}
	}
	defer func() { _ = rc.Close() }()

	data, err := io.ReadAll(io.LimitReader(rc, maxAssociatedFileBytes+1))
	if err != nil {
		return nil, &Error{Op: op, Sentinel: ErrFileIO, Cause: err}
	}
	if len(data) > maxAssociatedFileBytes {
		return nil, &Error{
			Op:       op,
			Sentinel: ErrInvalidArgument,
			Msg:      fmt.Sprintf("associated file %q exceeds max size of %d bytes", zf.Name, maxAssociatedFileBytes),
		}
	}
	return data, nil
}

func parseLabelLines(data []byte) []string {
	s := strings.ReplaceAll(string(data), "\r\n", "\n")
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return nil
	}
	return strings.Split(s, "\n")
}

func parseTrimmedLabelLines(data []byte) []string {
	lines := parseLabelLines(data)
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	return lines
}

func metadataHasAssociatedFiles(m *ModelMetadata) bool {
	if m == nil {
		return false
	}
	if len(m.AssociatedFiles) > 0 {
		return true
	}
	for _, in := range m.Inputs {
		if len(in.AssociatedFiles) > 0 {
			return true
		}
	}
	for _, out := range m.Outputs {
		if len(out.AssociatedFiles) > 0 {
			return true
		}
	}
	return false
}

func hydrateAssociatedFiles(m *ModelMetadata, files map[string][]byte) {
	fill := func(afs []AssociatedFile) {
		for i := range afs {
			if raw, ok := files[afs[i].Name]; ok {
				afs[i].Data = bytes.Clone(raw)
			}
		}
	}
	fill(m.AssociatedFiles)
	for i := range m.Inputs {
		fill(m.Inputs[i].AssociatedFiles)
	}
	for i := range m.Outputs {
		fill(m.Outputs[i].AssociatedFiles)
	}
}

// ParseModelMetadata parses a raw "TFLITE_METADATA" FlatBuffer (schema
// identifier "M001") using strictly bounds-checked decoding.
func ParseModelMetadata(flatbuf []byte) (*ModelMetadata, error) {
	if len(flatbuf) < 8 {
		return nil, fbError("metadata flatbuffer shorter than 8-byte header")
	}
	if string(flatbuf[4:8]) != metadataFileIdentifier {
		return nil, fbError(fmt.Sprintf("unexpected metadata file identifier %q, want %q", flatbuf[4:8], metadataFileIdentifier))
	}
	rootOffset := binary.LittleEndian.Uint32(flatbuf[0:4])
	if rootOffset < 8 || int64(rootOffset)+4 > int64(len(flatbuf)) {
		return nil, fbError(fmt.Sprintf("root table offset %d out of bounds (len=%d)", rootOffset, len(flatbuf)))
	}

	fb := fbBuf{b: flatbuf}
	root, err := fb.readTable(int64(rootOffset))
	if err != nil {
		return nil, err
	}

	meta := &ModelMetadata{}
	if meta.Name, err = root.stringField(0); err != nil {
		return nil, err
	}
	if meta.Description, err = root.stringField(1); err != nil {
		return nil, err
	}
	if meta.Version, err = root.stringField(2); err != nil {
		return nil, err
	}
	if meta.Author, err = root.stringField(4); err != nil {
		return nil, err
	}
	if meta.License, err = root.stringField(5); err != nil {
		return nil, err
	}
	if meta.AssociatedFiles, err = parseAssociatedFiles(root, 6, 1); err != nil {
		return nil, err
	}
	if meta.MinParserVer, err = root.stringField(7); err != nil {
		return nil, err
	}

	subgraphs, err := root.tableVec(3, 1)
	if err != nil {
		return nil, err
	}
	if len(subgraphs) > 0 {
		sg := subgraphs[0]
		if meta.Inputs, err = parseTensorMetadataList(sg, 2, 2); err != nil {
			return nil, err
		}
		if meta.Outputs, err = parseTensorMetadataList(sg, 3, 2); err != nil {
			return nil, err
		}
		sgFiles, fErr := parseAssociatedFiles(sg, 4, 2)
		if fErr != nil {
			return nil, fErr
		}
		if len(sgFiles) > 0 {
			meta.AssociatedFiles = append(meta.AssociatedFiles, sgFiles...)
		}
		customMeta, cErr := parseCustomMetadata(sg, 9, 2)
		if cErr != nil {
			return nil, cErr
		}
		if len(customMeta) > 0 {
			meta.CustomMetadata = customMeta
			for _, cm := range customMeta {
				if cm.Name == detectorMetadataName && len(cm.Data) > 0 && meta.Detector == nil {
					det, dErr := ParseDetectorMetadata(cm.Data)
					if dErr != nil {
						return nil, dErr
					}
					meta.Detector = det
				}
			}
		}
	}

	return meta, nil
}

// ParseDetectorMetadata parses a raw MediaPipe "DETECTOR_METADATA" FlatBuffer
// (schema identifier "V001") containing SSD anchor coordinates and tensor
// decoding parameters using strictly bounds-checked decoding.
func ParseDetectorMetadata(flatbuf []byte) (*DetectorMetadata, error) {
	if len(flatbuf) < 8 {
		return nil, fbDetError("detector metadata flatbuffer shorter than 8-byte header")
	}
	if string(flatbuf[4:8]) != detectorFileIdentifier {
		return nil, fbDetError(fmt.Sprintf("unexpected detector metadata file identifier %q, want %q", flatbuf[4:8], detectorFileIdentifier))
	}
	rootOffset := binary.LittleEndian.Uint32(flatbuf[0:4])
	if rootOffset < 8 || int64(rootOffset)+4 > int64(len(flatbuf)) {
		return nil, fbDetError(fmt.Sprintf("root table offset %d out of bounds (len=%d)", rootOffset, len(flatbuf)))
	}

	fb := fbBuf{b: flatbuf}
	root, err := fb.readTable(int64(rootOffset))
	if err != nil {
		return nil, err
	}

	out := &DetectorMetadata{}
	if out.MinParserVer, err = root.stringField(0); err != nil {
		return nil, err
	}

	if ssdOpts, hasSSD, sErr := root.tableField(1, 1); sErr != nil {
		return nil, sErr
	} else if hasSSD {
		if fixedSchema, hasFixed, fErr := ssdOpts.tableField(0, 2); fErr != nil {
			return nil, fErr
		} else if hasFixed {
			anchorTbls, aErr := fixedSchema.tableVec(0, 3)
			if aErr != nil {
				return nil, aErr
			}
			if len(anchorTbls) > 0 {
				anchors := make([]FixedAnchor, len(anchorTbls))
				for i, at := range anchorTbls {
					if anchors[i].XCenter, _, err = at.float32Field(0); err != nil {
						return nil, err
					}
					if anchors[i].YCenter, _, err = at.float32Field(1); err != nil {
						return nil, err
					}
					if anchors[i].Width, _, err = at.float32Field(2); err != nil {
						return nil, err
					}
					if anchors[i].Height, _, err = at.float32Field(3); err != nil {
						return nil, err
					}
				}
				out.Anchors = anchors
			}
		}
	}

	if decTbl, hasDec, dErr := root.tableField(2, 1); dErr != nil {
		return nil, dErr
	} else if hasDec {
		dec := &TensorsDecodingOptions{}
		if dec.NumClasses, _, err = decTbl.int32Field(0); err != nil {
			return nil, err
		}
		if dec.NumBoxes, _, err = decTbl.int32Field(1); err != nil {
			return nil, err
		}
		if dec.NumCoords, _, err = decTbl.int32Field(2); err != nil {
			return nil, err
		}
		if dec.KeypointCoordOffset, _, err = decTbl.int32Field(3); err != nil {
			return nil, err
		}
		if dec.NumKeypoints, _, err = decTbl.int32Field(4); err != nil {
			return nil, err
		}
		if dec.NumValuesPerKeypoint, _, err = decTbl.int32Field(5); err != nil {
			return nil, err
		}
		if dec.XScale, _, err = decTbl.float32Field(6); err != nil {
			return nil, err
		}
		if dec.YScale, _, err = decTbl.float32Field(7); err != nil {
			return nil, err
		}
		if dec.WScale, _, err = decTbl.float32Field(8); err != nil {
			return nil, err
		}
		if dec.HScale, _, err = decTbl.float32Field(9); err != nil {
			return nil, err
		}
		if dec.ApplyExponentialOnBoxSize, _, err = decTbl.boolField(10); err != nil {
			return nil, err
		}
		if dec.SigmoidScore, _, err = decTbl.boolField(11); err != nil {
			return nil, err
		}
		out.Decoding = dec
	}

	return out, nil
}

func parseCustomMetadata(parent fbTable, slot, depth int) ([]CustomMetadata, error) {
	tables, err := parent.tableVec(slot, depth)
	if err != nil {
		return nil, err
	}
	if len(tables) == 0 {
		return nil, nil
	}
	out := make([]CustomMetadata, len(tables))
	for i, tbl := range tables {
		if out[i].Name, err = tbl.stringField(0); err != nil {
			return nil, err
		}
		if out[i].Data, err = tbl.byteVec(1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func parseTensorMetadataList(sg fbTable, slot, depth int) ([]TensorMetadata, error) {
	tables, err := sg.tableVec(slot, depth)
	if err != nil {
		return nil, err
	}
	if len(tables) == 0 {
		return nil, nil
	}
	out := make([]TensorMetadata, len(tables))
	for i, tbl := range tables {
		if out[i].Name, err = tbl.stringField(0); err != nil {
			return nil, err
		}
		if out[i].Description, err = tbl.stringField(1); err != nil {
			return nil, err
		}
		if out[i].Content, err = parseContentProperties(tbl, 3, depth+1); err != nil {
			return nil, err
		}
		if out[i].Normalization, out[i].ScoreThresholding, err = parseProcessUnits(tbl, 4, depth+1); err != nil {
			return nil, err
		}
		if out[i].AssociatedFiles, err = parseAssociatedFiles(tbl, 6, depth+1); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func parseContentProperties(tm fbTable, slot, depth int) (*ContentProperties, error) {
	contentTbl, hasContent, err := tm.tableField(slot, depth)
	if err != nil || !hasContent {
		return nil, err
	}
	propType, ok, tErr := contentTbl.uint8Field(0)
	if tErr != nil {
		return nil, tErr
	}
	if !ok || ContentType(propType) == ContentNone {
		return nil, nil
	}
	cp := &ContentProperties{Type: ContentType(propType)}
	switch cp.Type {
	case ContentFeature:
		return cp, nil
	case ContentImage:
		imgTbl, hasImg, iErr := contentTbl.tableField(1, depth+1)
		if iErr != nil || !hasImg {
			return cp, iErr
		}
		cs, _, csErr := imgTbl.uint8Field(0)
		if csErr != nil {
			return nil, csErr
		}
		imgProps := &ImageProperties{ColorSpace: ColorSpaceType(cs)}
		szTbl, hasSz, sErr := imgTbl.tableField(1, depth+2)
		if sErr != nil {
			return nil, sErr
		}
		if hasSz {
			w, _, wErr := szTbl.uint32Field(0)
			if wErr != nil {
				return nil, wErr
			}
			h, _, hErr := szTbl.uint32Field(1)
			if hErr != nil {
				return nil, hErr
			}
			imgProps.DefaultSize = &ImageSize{Width: w, Height: h}
		}
		cp.Image = imgProps
	case ContentBoundingBox:
		bbTbl, hasBB, bErr := contentTbl.tableField(1, depth+1)
		if bErr != nil || !hasBB {
			return cp, bErr
		}
		idx, iErr := bbTbl.uint32Vec(0)
		if iErr != nil {
			return nil, iErr
		}
		bbType, _, btErr := bbTbl.uint8Field(1)
		if btErr != nil {
			return nil, btErr
		}
		coordType, _, ctErr := bbTbl.uint8Field(2)
		if ctErr != nil {
			return nil, ctErr
		}
		cp.BoundingBox = &BoundingBoxProperties{
			Index:          idx,
			Type:           BoundingBoxType(bbType),
			CoordinateType: CoordinateType(coordType),
		}
	case ContentAudio:
		audTbl, hasAud, aErr := contentTbl.tableField(1, depth+1)
		if aErr != nil || !hasAud {
			return cp, aErr
		}
		sr, _, srErr := audTbl.uint32Field(0)
		if srErr != nil {
			return nil, srErr
		}
		ch, _, chErr := audTbl.uint32Field(1)
		if chErr != nil {
			return nil, chErr
		}
		cp.Audio = &AudioProperties{
			SampleRate: sr,
			Channels:   ch,
		}
	}
	return cp, nil
}

func parseProcessUnits(tm fbTable, slot, depth int) (*NormalizationStats, *ScoreThresholding, error) {
	units, err := tm.tableVec(slot, depth)
	if err != nil {
		return nil, nil, err
	}
	var (
		norm   *NormalizationStats
		thresh *ScoreThresholding
	)
	for _, pu := range units {
		optType, ok, pErr := pu.uint8Field(0)
		if pErr != nil {
			return nil, nil, pErr
		}
		if !ok {
			continue
		}
		switch optType {
		case 1: // ProcessUnitOptions_NormalizationOptions
			if norm != nil {
				continue
			}
			normTbl, hasOpts, oErr := pu.tableField(1, depth+1)
			if oErr != nil {
				return nil, nil, oErr
			}
			if !hasOpts {
				continue
			}
			mean, mErr := normTbl.float32Vec(0)
			if mErr != nil {
				return nil, nil, mErr
			}
			std, sErr := normTbl.float32Vec(1)
			if sErr != nil {
				return nil, nil, sErr
			}
			norm = &NormalizationStats{
				Mean: mean,
				Std:  std,
			}
		case 3: // ProcessUnitOptions_ScoreThresholdingOptions
			if thresh != nil {
				continue
			}
			threshTbl, hasOpts, oErr := pu.tableField(1, depth+1)
			if oErr != nil {
				return nil, nil, oErr
			}
			if !hasOpts {
				continue
			}
			val, _, vErr := threshTbl.float32Field(0)
			if vErr != nil {
				return nil, nil, vErr
			}
			thresh = &ScoreThresholding{GlobalThreshold: val}
		}
	}
	return norm, thresh, nil
}

func parseAssociatedFiles(parent fbTable, slot, depth int) ([]AssociatedFile, error) {
	tables, err := parent.tableVec(slot, depth)
	if err != nil {
		return nil, err
	}
	if len(tables) == 0 {
		return nil, nil
	}
	out := make([]AssociatedFile, len(tables))
	for i, tbl := range tables {
		if out[i].Name, err = tbl.stringField(0); err != nil {
			return nil, err
		}
		if out[i].Description, err = tbl.stringField(1); err != nil {
			return nil, err
		}
		typ, _, tErr := tbl.int8Field(2)
		if tErr != nil {
			return nil, tErr
		}
		out[i].Type = associatedFileTypeString(typ)
		if out[i].Locale, err = tbl.stringField(3); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func associatedFileTypeString(v int8) string {
	switch v {
	case 0:
		return "UNKNOWN"
	case 1:
		return "DESCRIPTIONS"
	case 2:
		return "TENSOR_AXIS_LABELS"
	case 3:
		return "TENSOR_VALUE_LABELS"
	case 4:
		return "TENSOR_AXIS_SCORE_CALIBRATION"
	case 5:
		return "VOCABULARY"
	case 6:
		return "SCANN_INDEX_FILE"
	default:
		return fmt.Sprintf("AssociatedFileType(%d)", v)
	}
}

type fbBuf struct {
	b []byte
}

type fbTable struct {
	fb         fbBuf
	tablePos   int64
	vtablePos  int64
	vtableSize int64
	tableSize  int64
}

func fbError(msg string) error {
	return &Error{Op: "ParseModelMetadata", Sentinel: ErrInvalidFlatbuffer, Msg: msg}
}

func fbDetError(msg string) error {
	return &Error{Op: "ParseDetectorMetadata", Sentinel: ErrInvalidFlatbuffer, Msg: msg}
}

func (fb fbBuf) readTable(pos int64) (fbTable, error) {
	n := int64(len(fb.b))
	if pos < 8 || pos+4 > n {
		return fbTable{}, fbError(fmt.Sprintf("table offset %d out of bounds (len=%d)", pos, n))
	}
	soffset := int32(binary.LittleEndian.Uint32(fb.b[pos : pos+4]))
	vtablePos := pos - int64(soffset)
	if vtablePos < 8 || vtablePos+4 > n {
		return fbTable{}, fbError(fmt.Sprintf("vtable offset %d out of bounds (len=%d)", vtablePos, n))
	}
	vtableSize := int64(binary.LittleEndian.Uint16(fb.b[vtablePos : vtablePos+2]))
	tableSize := int64(binary.LittleEndian.Uint16(fb.b[vtablePos+2 : vtablePos+4]))
	if vtableSize < 4 || vtableSize%2 != 0 || vtablePos+vtableSize > n {
		return fbTable{}, fbError(fmt.Sprintf("invalid vtable size %d at %d (len=%d)", vtableSize, vtablePos, n))
	}
	if tableSize < 4 || pos+tableSize > n {
		return fbTable{}, fbError(fmt.Sprintf("invalid table size %d at %d (len=%d)", tableSize, pos, n))
	}
	return fbTable{
		fb:         fb,
		tablePos:   pos,
		vtablePos:  vtablePos,
		vtableSize: vtableSize,
		tableSize:  tableSize,
	}, nil
}

func (fb fbBuf) uoffsetTarget(pos int64) (int64, error) {
	n := int64(len(fb.b))
	if pos < 8 || pos+4 > n {
		return 0, fbError(fmt.Sprintf("uoffset position %d out of bounds (len=%d)", pos, n))
	}
	uoff := binary.LittleEndian.Uint32(fb.b[pos : pos+4])
	if uoff < 4 {
		return 0, fbError(fmt.Sprintf("invalid small uoffset %d at %d", uoff, pos))
	}
	target := pos + int64(uoff)
	if target >= n {
		return 0, fbError(fmt.Sprintf("uoffset target %d out of bounds (len=%d)", target, n))
	}
	return target, nil
}

func (t fbTable) fieldPos(slot int, width int64) (int64, bool, error) {
	if slot < 0 {
		return 0, false, fbError(fmt.Sprintf("negative vtable slot %d", slot))
	}
	vtOff := int64(4) + 2*int64(slot)
	if vtOff+2 > t.vtableSize {
		return 0, false, nil
	}
	relOff := int64(binary.LittleEndian.Uint16(t.fb.b[t.vtablePos+vtOff : t.vtablePos+vtOff+2]))
	if relOff == 0 {
		return 0, false, nil
	}
	if relOff < 4 || relOff+width > t.tableSize {
		return 0, false, fbError(fmt.Sprintf("field offset %d (width %d) out of table bounds (tableSize=%d)", relOff, width, t.tableSize))
	}
	return t.tablePos + relOff, true, nil
}

func (t fbTable) uint8Field(slot int) (uint8, bool, error) {
	pos, ok, err := t.fieldPos(slot, 1)
	if err != nil || !ok {
		return 0, ok, err
	}
	return t.fb.b[pos], true, nil
}

func (t fbTable) int8Field(slot int) (int8, bool, error) {
	v, ok, err := t.uint8Field(slot)
	return int8(v), ok, err
}

func (t fbTable) boolField(slot int) (bool, bool, error) {
	v, ok, err := t.uint8Field(slot)
	return v != 0, ok, err
}

func (t fbTable) int32Field(slot int) (int32, bool, error) {
	v, ok, err := t.uint32Field(slot)
	return int32(v), ok, err
}

func (t fbTable) byteVec(slot int) ([]byte, error) {
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return nil, err
	}
	vecPos, err := t.fb.uoffsetTarget(pos)
	if err != nil {
		return nil, err
	}
	n := int64(len(t.fb.b))
	if vecPos+4 > n {
		return nil, fbError(fmt.Sprintf("byte vector header at %d out of bounds (len=%d)", vecPos, n))
	}
	cnt := int64(binary.LittleEndian.Uint32(t.fb.b[vecPos : vecPos+4]))
	start := vecPos + 4
	if cnt > n-start {
		return nil, fbError(fmt.Sprintf("byte vector count %d at %d exceeds buffer (len=%d)", cnt, start, n))
	}
	if cnt == 0 {
		return nil, nil
	}
	return bytes.Clone(t.fb.b[start : start+cnt]), nil
}

func (t fbTable) stringField(slot int) (string, error) {
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return "", err
	}
	strPos, err := t.fb.uoffsetTarget(pos)
	if err != nil {
		return "", err
	}
	n := int64(len(t.fb.b))
	if strPos+4 > n {
		return "", fbError(fmt.Sprintf("string header at %d out of bounds (len=%d)", strPos, n))
	}
	strLen := int64(binary.LittleEndian.Uint32(t.fb.b[strPos : strPos+4]))
	dataStart := strPos + 4
	if strLen > n-dataStart {
		return "", fbError(fmt.Sprintf("string length %d at %d exceeds buffer (len=%d)", strLen, dataStart, n))
	}
	return string(t.fb.b[dataStart : dataStart+strLen]), nil
}

func (t fbTable) uint32Field(slot int) (uint32, bool, error) {
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return 0, ok, err
	}
	return binary.LittleEndian.Uint32(t.fb.b[pos : pos+4]), true, nil
}

func (t fbTable) float32Field(slot int) (float32, bool, error) {
	v, ok, err := t.uint32Field(slot)
	if err != nil || !ok {
		return 0, ok, err
	}
	return math.Float32frombits(v), true, nil
}

func (t fbTable) vecHeader4(slot int, kind string) (dataStart int64, count int, ok bool, err error) {
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return 0, 0, false, err
	}
	vecPos, err := t.fb.uoffsetTarget(pos)
	if err != nil {
		return 0, 0, false, err
	}
	n := int64(len(t.fb.b))
	if vecPos+4 > n {
		return 0, 0, false, fbError(fmt.Sprintf("%s vector header at %d out of bounds (len=%d)", kind, vecPos, n))
	}
	cnt := int64(binary.LittleEndian.Uint32(t.fb.b[vecPos : vecPos+4]))
	start := vecPos + 4
	if cnt > (n-start)/4 {
		return 0, 0, false, fbError(fmt.Sprintf("%s vector count %d at %d exceeds buffer (len=%d)", kind, cnt, start, n))
	}
	if cnt == 0 {
		return start, 0, false, nil
	}
	return start, int(cnt), true, nil
}

func (t fbTable) uint32Vec(slot int) ([]uint32, error) {
	dataStart, count, ok, err := t.vecHeader4(slot, "uint32")
	if err != nil || !ok {
		return nil, err
	}
	out := make([]uint32, count)
	for i := range count {
		off := dataStart + int64(i)*4
		out[i] = binary.LittleEndian.Uint32(t.fb.b[off : off+4])
	}
	return out, nil
}

func (t fbTable) float32Vec(slot int) ([]float32, error) {
	dataStart, count, ok, err := t.vecHeader4(slot, "float32")
	if err != nil || !ok {
		return nil, err
	}
	out := make([]float32, count)
	for i := range count {
		off := dataStart + int64(i)*4
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.fb.b[off : off+4]))
	}
	return out, nil
}

func (t fbTable) tableField(slot, depth int) (fbTable, bool, error) {
	if depth > maxFlatBufferDepth {
		return fbTable{}, false, fbError("flatbuffer nesting exceeds max depth")
	}
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return fbTable{}, false, err
	}
	target, err := t.fb.uoffsetTarget(pos)
	if err != nil {
		return fbTable{}, false, err
	}
	tbl, err := t.fb.readTable(target)
	if err != nil {
		return fbTable{}, false, err
	}
	return tbl, true, nil
}

func (t fbTable) tableVec(slot, depth int) ([]fbTable, error) {
	if depth > maxFlatBufferDepth {
		return nil, fbError("flatbuffer nesting exceeds max depth")
	}
	pos, ok, err := t.fieldPos(slot, 4)
	if err != nil || !ok {
		return nil, err
	}
	vecPos, err := t.fb.uoffsetTarget(pos)
	if err != nil {
		return nil, err
	}
	n := int64(len(t.fb.b))
	if vecPos+4 > n {
		return nil, fbError(fmt.Sprintf("table vector header at %d out of bounds (len=%d)", vecPos, n))
	}
	count := int64(binary.LittleEndian.Uint32(t.fb.b[vecPos : vecPos+4]))
	dataStart := vecPos + 4
	if count > (n-dataStart)/4 {
		return nil, fbError(fmt.Sprintf("table vector count %d at %d exceeds buffer (len=%d)", count, dataStart, n))
	}
	if count == 0 {
		return nil, nil
	}
	out := make([]fbTable, int(count))
	for i := range int(count) {
		elemPos := dataStart + int64(i)*4
		target, uErr := t.fb.uoffsetTarget(elemPos)
		if uErr != nil {
			return nil, uErr
		}
		tbl, tErr := t.fb.readTable(target)
		if tErr != nil {
			return nil, tErr
		}
		out[i] = tbl
	}
	return out, nil
}
