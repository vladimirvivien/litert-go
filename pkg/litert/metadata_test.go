package litert_test

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

type fbSlotSpec struct {
	slot   int
	width  int // 1 (uint8/int8) or 4 (uoffset or inline uint32/float32)
	u8     uint8
	fixed4 *[4]byte
	build  func() int
}

type testFBBuilder struct {
	buf []byte
}

func newTestFBBuilder() *testFBBuilder {
	return newTestFBBuilderWithID("M001")
}

func newTestFBBuilderWithID(id string) *testFBBuilder {
	b := &testFBBuilder{buf: make([]byte, 8)}
	copy(b.buf[4:8], id)
	return b
}

func (b *testFBBuilder) addByteVec(vals []byte) int {
	b.align(4)
	pos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(len(vals)))
	b.buf = append(b.buf, vals...)
	return pos
}

func (b *testFBBuilder) align(n int) {
	for len(b.buf)%n != 0 {
		b.buf = append(b.buf, 0)
	}
}

func (b *testFBBuilder) putU16(pos int, v uint16) {
	binary.LittleEndian.PutUint16(b.buf[pos:pos+2], v)
}

func (b *testFBBuilder) putU32(pos int, v uint32) {
	binary.LittleEndian.PutUint32(b.buf[pos:pos+4], v)
}

func (b *testFBBuilder) patchUOffset(fieldPos, targetPos int) {
	b.putU32(fieldPos, uint32(targetPos-fieldPos))
}

func (b *testFBBuilder) finish(buildRoot func() int) []byte {
	rootPos := buildRoot()
	b.putU32(0, uint32(rootPos))
	return b.buf
}

func (b *testFBBuilder) addString(s string) int {
	b.align(4)
	pos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(len(s)))
	b.buf = append(b.buf, s...)
	b.buf = append(b.buf, 0)
	return pos
}

func (b *testFBBuilder) uint32Slot(slot int, val uint32) fbSlotSpec {
	var raw [4]byte
	binary.LittleEndian.PutUint32(raw[:], val)
	return fbSlotSpec{slot: slot, width: 4, fixed4: &raw}
}

func (b *testFBBuilder) float32Slot(slot int, val float32) fbSlotSpec {
	return b.uint32Slot(slot, math.Float32bits(val))
}

func (b *testFBBuilder) addUint32Vec(vals []uint32) int {
	b.align(4)
	pos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(len(vals)))
	for _, v := range vals {
		b.buf = binary.LittleEndian.AppendUint32(b.buf, v)
	}
	return pos
}

func (b *testFBBuilder) addFloat32Vec(vals []float32) int {
	b.align(4)
	pos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(len(vals)))
	for _, v := range vals {
		b.buf = binary.LittleEndian.AppendUint32(b.buf, math.Float32bits(v))
	}
	return pos
}

func (b *testFBBuilder) addTableVec(builders []func() int) int {
	b.align(4)
	vecPos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(len(builders)))
	elemPositions := make([]int, len(builders))
	for i := range builders {
		elemPositions[i] = len(b.buf)
		b.buf = append(b.buf, 0, 0, 0, 0)
	}
	for i, fn := range builders {
		targetPos := fn()
		b.patchUOffset(elemPositions[i], targetPos)
	}
	return vecPos
}

func (b *testFBBuilder) addTable(numSlots int, fields []fbSlotSpec) int {
	b.align(4)
	vtablePos := len(b.buf)
	vtableSize := 4 + 2*numSlots
	b.buf = append(b.buf, make([]byte, vtableSize)...)
	b.align(4)

	tablePos := len(b.buf)
	b.buf = binary.LittleEndian.AppendUint32(b.buf, uint32(int32(tablePos-vtablePos)))

	type pendingRef struct {
		fieldPos int
		build    func() int
	}
	var pending []pendingRef

	for _, f := range fields {
		if f.width == 4 {
			b.align(4)
		}
		relOff := len(b.buf) - tablePos
		b.putU16(vtablePos+4+2*f.slot, uint16(relOff))
		if f.width == 1 {
			b.buf = append(b.buf, f.u8)
			continue
		}
		if f.fixed4 != nil {
			b.buf = append(b.buf, f.fixed4[:]...)
			continue
		}
		fieldPos := len(b.buf)
		b.buf = append(b.buf, 0, 0, 0, 0)
		pending = append(pending, pendingRef{fieldPos: fieldPos, build: f.build})
	}

	tableSize := len(b.buf) - tablePos
	b.putU16(vtablePos, uint16(vtableSize))
	b.putU16(vtablePos+2, uint16(tableSize))

	for _, p := range pending {
		targetPos := p.build()
		b.patchUOffset(p.fieldPos, targetPos)
	}
	return tablePos
}

func (b *testFBBuilder) stringSlot(slot int, val string) fbSlotSpec {
	return fbSlotSpec{
		slot:  slot,
		width: 4,
		build: func() int { return b.addString(val) },
	}
}

func (b *testFBBuilder) addAssocFile(name, desc string, typ int8, locale string) int {
	return b.addTable(5, []fbSlotSpec{
		b.stringSlot(0, name),
		b.stringSlot(1, desc),
		{slot: 2, width: 1, u8: uint8(typ)},
		b.stringSlot(3, locale),
	})
}

func makeZipTrailer(t *testing.T, prefix []byte, entries map[string]string, dirs ...string) []byte {
	t.Helper()
	var buf bytes.Buffer
	buf.Write(prefix)
	zw := zip.NewWriter(&buf)
	for _, dir := range dirs {
		if _, err := zw.Create(dir); err != nil {
			t.Fatal(err)
		}
	}
	for name, content := range entries {
		w, err := zw.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(content)); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestParseModelMetadataFull(t *testing.T) {
	b := newTestFBBuilder()
	flatbuf := b.finish(func() int {
		return b.addTable(9, []fbSlotSpec{
			b.stringSlot(0, "mobilenet_v3"),
			b.stringSlot(1, "Image classifier"),
			b.stringSlot(2, "v1"),
			{
				slot:  3,
				width: 4,
				build: func() int {
					return b.addTableVec([]func() int{
						func() int {
							return b.addTable(6, []fbSlotSpec{
								b.stringSlot(0, "serving_default"),
								{
									slot:  2,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int {
												return b.addTable(7, []fbSlotSpec{
													b.stringSlot(0, "image"),
													b.stringSlot(1, "RGB input image"),
													{
														slot:  3,
														width: 4,
														build: func() int {
															return b.addTable(2, []fbSlotSpec{
																{slot: 0, width: 1, u8: uint8(litert.ContentImage)},
																{
																	slot:  1,
																	width: 4,
																	build: func() int {
																		return b.addTable(2, []fbSlotSpec{
																			{slot: 0, width: 1, u8: uint8(litert.ColorSpaceRGB)},
																			{
																				slot:  1,
																				width: 4,
																				build: func() int {
																					return b.addTable(2, []fbSlotSpec{
																						b.uint32Slot(0, 224),
																						b.uint32Slot(1, 224),
																					})
																				},
																			},
																		})
																	},
																},
															})
														},
													},
													{
														slot:  4,
														width: 4,
														build: func() int {
															return b.addTableVec([]func() int{
																func() int {
																	// ScoreThresholdingOptions = 3
																	return b.addTable(2, []fbSlotSpec{
																		{slot: 0, width: 1, u8: 3},
																		{
																			slot:  1,
																			width: 4,
																			build: func() int {
																				return b.addTable(1, []fbSlotSpec{
																					b.float32Slot(0, 0.35),
																				})
																			},
																		},
																	})
																},
																func() int {
																	// NormalizationOptions = 1
																	return b.addTable(2, []fbSlotSpec{
																		{slot: 0, width: 1, u8: 1},
																		{
																			slot:  1,
																			width: 4,
																			build: func() int {
																				return b.addTable(2, []fbSlotSpec{
																					{slot: 0, width: 4, build: func() int { return b.addFloat32Vec([]float32{127.5, 127.5, 127.5}) }},
																					{slot: 1, width: 4, build: func() int { return b.addFloat32Vec([]float32{127.5, 127.5, 127.5}) }},
																				})
																			},
																		},
																	})
																},
															})
														},
													},
													{
														slot:  6,
														width: 4,
														build: func() int {
															return b.addTableVec([]func() int{
																func() int { return b.addAssocFile("vocab.txt", "Token vocabulary", 5, "en") },
																func() int { return b.addAssocFile("scann.ldb", "Index", 6, "") },
																func() int { return b.addAssocFile("future.bin", "Future", 99, "") },
															})
														},
													},
												})
											},
										})
									},
								},
								{
									slot:  3,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int {
												return b.addTable(7, []fbSlotSpec{
													b.stringSlot(0, "probability"),
													b.stringSlot(1, "Class probabilities"),
													{
														slot:  6,
														width: 4,
														build: func() int {
															return b.addTableVec([]func() int{
																func() int { return b.addAssocFile("labels.txt", "ImageNet classes", 2, "en-US") },
																func() int { return b.addAssocFile("values.txt", "Value labels", 3, "") },
																func() int { return b.addAssocFile("calib.csv", "Score calibration", 4, "") },
															})
														},
													},
												})
											},
										})
									},
								},
								{
									slot:  4,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int { return b.addAssocFile("subgraph_readme.txt", "Subgraph notes", 1, "en") },
										})
									},
								},
							})
						},
					})
				},
			},
			b.stringSlot(4, "LiteRT Authors"),
			b.stringSlot(5, "Apache-2.0"),
			{
				slot:  6,
				width: 4,
				build: func() int {
					return b.addTableVec([]func() int{
						func() int { return b.addAssocFile("readme.txt", "Usage guide", 0, "en") },
					})
				},
			},
			b.stringSlot(7, "1.4.0"),
			// Unknown future slot 8 should be safely ignored.
			b.stringSlot(8, "extra_future_field"),
		})
	})

	meta, err := litert.ParseModelMetadata(flatbuf)
	if err != nil {
		t.Fatalf("ParseModelMetadata: %v", err)
	}
	if meta.Name != "mobilenet_v3" || meta.Description != "Image classifier" ||
		meta.Version != "v1" || meta.Author != "LiteRT Authors" ||
		meta.License != "Apache-2.0" || meta.MinParserVer != "1.4.0" {
		t.Fatalf("unexpected top-level ModelMetadata: %+v", meta)
	}
	if len(meta.Inputs) != 1 || meta.Inputs[0].Name != "image" || meta.Inputs[0].Description != "RGB input image" {
		t.Fatalf("unexpected Inputs: %+v", meta.Inputs)
	}
	norm := meta.Inputs[0].Normalization
	if norm == nil || !slices.Equal(norm.Mean, []float32{127.5, 127.5, 127.5}) || !slices.Equal(norm.Std, []float32{127.5, 127.5, 127.5}) {
		t.Fatalf("unexpected Normalization: %+v", norm)
	}
	if gotNorm, ok := meta.InputNormalization(0); !ok || gotNorm != norm {
		t.Fatalf("InputNormalization(0) = %v, %v", gotNorm, ok)
	}
	if _, ok := meta.InputNormalization(9); ok {
		t.Fatal("InputNormalization(9) should be false")
	}
	cp := meta.Inputs[0].Content
	if cp == nil || cp.Type != litert.ContentImage || cp.Image == nil || cp.Image.ColorSpace != litert.ColorSpaceRGB ||
		cp.Image.DefaultSize == nil || cp.Image.DefaultSize.Width != 224 || cp.Image.DefaultSize.Height != 224 {
		t.Fatalf("unexpected input ContentProperties: %+v", cp)
	}
	if meta.Inputs[0].ScoreThresholding == nil || meta.Inputs[0].ScoreThresholding.GlobalThreshold != 0.35 {
		t.Fatalf("unexpected ScoreThresholding: %+v", meta.Inputs[0].ScoreThresholding)
	}
	inFiles := meta.Inputs[0].AssociatedFiles
	if len(inFiles) != 3 ||
		inFiles[0].Type != "VOCABULARY" || inFiles[0].Locale != "en" ||
		inFiles[1].Type != "SCANN_INDEX_FILE" ||
		inFiles[2].Type != "AssociatedFileType(99)" {
		t.Fatalf("unexpected input AssociatedFiles: %+v", inFiles)
	}
	if len(meta.Outputs) != 1 || meta.Outputs[0].Name != "probability" {
		t.Fatalf("unexpected Outputs: %+v", meta.Outputs)
	}
	outFiles := meta.Outputs[0].AssociatedFiles
	if len(outFiles) != 3 ||
		outFiles[0].Type != "TENSOR_AXIS_LABELS" || outFiles[0].Locale != "en-US" ||
		outFiles[1].Type != "TENSOR_VALUE_LABELS" ||
		outFiles[2].Type != "TENSOR_AXIS_SCORE_CALIBRATION" {
		t.Fatalf("unexpected output AssociatedFiles: %+v", outFiles)
	}
	if len(meta.AssociatedFiles) != 2 ||
		meta.AssociatedFiles[0].Name != "readme.txt" || meta.AssociatedFiles[0].Type != "UNKNOWN" ||
		meta.AssociatedFiles[1].Name != "subgraph_readme.txt" || meta.AssociatedFiles[1].Type != "DESCRIPTIONS" {
		t.Fatalf("unexpected model AssociatedFiles: %+v", meta.AssociatedFiles)
	}
}

func TestParseModelMetadataMinimalAndNegativeSOffset(t *testing.T) {
	b := newTestFBBuilder()
	empty := b.finish(func() int {
		return b.addTable(0, nil)
	})
	meta, err := litert.ParseModelMetadata(empty)
	if err != nil {
		t.Fatalf("ParseModelMetadata empty: %v", err)
	}
	if meta.Name != "" || len(meta.Inputs) != 0 || len(meta.Outputs) != 0 {
		t.Fatalf("expected zero metadata, got %+v", meta)
	}

	// Build a table whose vtable lies AFTER the table (negative soffset).
	neg := make([]byte, 32)
	binary.LittleEndian.PutUint32(neg[0:4], 8) // rootOffset = 8
	copy(neg[4:8], "M001")
	// table at offset 8, vtable at offset 16 => soffset = 8 - 16 = -8
	sOff := int32(-8)
	binary.LittleEndian.PutUint32(neg[8:12], uint32(sOff))
	binary.LittleEndian.PutUint16(neg[16:18], 4) // vtableSize
	binary.LittleEndian.PutUint16(neg[18:20], 4) // tableSize
	if _, err := litert.ParseModelMetadata(neg); err != nil {
		t.Fatalf("ParseModelMetadata negative soffset failed: %v", err)
	}
}

func TestParseModelMetadataMalformed(t *testing.T) {
	badVTable := func(vtLen, tblLen uint16, rel uint16) []byte {
		buf := make([]byte, 40)
		binary.LittleEndian.PutUint32(buf[0:4], 16) // root at 16
		copy(buf[4:8], "M001")
		// vtable at 8 => soffset = 16 - 8 = 8
		binary.LittleEndian.PutUint32(buf[16:20], 8)
		binary.LittleEndian.PutUint16(buf[8:10], vtLen)
		binary.LittleEndian.PutUint16(buf[10:12], tblLen)
		binary.LittleEndian.PutUint16(buf[12:14], rel)
		return buf
	}

	// Table with huge vector count in NormalizationOptions.
	hugeVec := func() []byte {
		buf := make([]byte, 128)
		binary.LittleEndian.PutUint32(buf[0:4], 8)
		copy(buf[4:8], "M001")
		// Use builder layout and corrupt vector length at the end.
		b := newTestFBBuilder()
		out := b.finish(func() int {
			return b.addTable(1, []fbSlotSpec{
				b.stringSlot(0, "abc"),
			})
		})
		// Overwrite the string length near the end with 0xffffffff.
		strPos := len(out) - 8 // len(4) + "abc\0"(4)
		binary.LittleEndian.PutUint32(out[strPos:strPos+4], 0xffffffff)
		_ = buf
		return out
	}()

	// Corrupt NormalizationOptions vector count.
	corruptFloatVec := func() []byte {
		b := newTestFBBuilder()
		out := b.finish(func() int {
			return b.addTable(4, []fbSlotSpec{
				{
					slot:  3,
					width: 4,
					build: func() int {
						return b.addTableVec([]func() int{
							func() int {
								return b.addTable(4, []fbSlotSpec{
									{
										slot:  2,
										width: 4,
										build: func() int {
											return b.addTableVec([]func() int{
												func() int {
													return b.addTable(5, []fbSlotSpec{
														{
															slot:  4,
															width: 4,
															build: func() int {
																return b.addTableVec([]func() int{
																	func() int {
																		return b.addTable(2, []fbSlotSpec{
																			{slot: 0, width: 1, u8: 1},
																			{
																				slot:  1,
																				width: 4,
																				build: func() int {
																					return b.addTable(2, []fbSlotSpec{
																						{slot: 0, width: 4, build: func() int { return b.addFloat32Vec([]float32{1.0}) }},
																					})
																				},
																			},
																		})
																	},
																})
															},
														},
													})
												},
											})
										},
									},
								})
							},
						})
					},
				},
			})
		})
		// Float vec (len=1, val=1.0) sits in last 8 bytes of out.
		binary.LittleEndian.PutUint32(out[len(out)-8:len(out)-4], 0x7fffffff)
		return out
	}()

	// Bad soffset pointing before byte 8.
	badSOffset := make([]byte, 32)
	binary.LittleEndian.PutUint32(badSOffset[0:4], 8)
	copy(badSOffset[4:8], "M001")
	binary.LittleEndian.PutUint32(badSOffset[8:12], 4) // vtablePos = 8 - 4 = 4 (< 8)

	// Bad small uoffset (< 4) for string slot 0.
	badUOffset := badVTable(6, 8, 4)
	binary.LittleEndian.PutUint32(badUOffset[20:24], 2) // uoff = 2 < 4

	// Out-of-bounds uoffset target.
	oobUOffset := badVTable(6, 8, 4)
	binary.LittleEndian.PutUint32(oobUOffset[20:24], 9999)

	cases := []struct {
		name string
		data []byte
	}{
		{"nil", nil},
		{"short_4", []byte{1, 2, 3, 4}},
		{"wrong_ident", []byte{8, 0, 0, 0, 'T', 'F', 'L', '3', 0, 0, 0, 0}},
		{"root_below_8", []byte{4, 0, 0, 0, 'M', '0', '0', '1', 0, 0, 0, 0}},
		{"root_oob", []byte{100, 0, 0, 0, 'M', '0', '0', '1', 0, 0, 0, 0}},
		{"bad_soffset", badSOffset},
		{"odd_vtable_size", badVTable(5, 8, 0)},
		{"tiny_vtable_size", badVTable(2, 8, 0)},
		{"oob_vtable_size", badVTable(100, 8, 0)},
		{"tiny_table_size", badVTable(6, 2, 0)},
		{"oob_table_size", badVTable(6, 100, 0)},
		{"field_rel_below_4", badVTable(6, 8, 2)},
		{"field_rel_oob", badVTable(6, 8, 6)},
		{"bad_uoffset", badUOffset},
		{"oob_uoffset", oobUOffset},
		{"huge_string_len", hugeVec},
		{"huge_float_vec_len", corruptFloatVec},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			meta, err := litert.ParseModelMetadata(tc.data)
			if meta != nil {
				t.Fatalf("expected nil metadata on error, got %+v", meta)
			}
			if !errors.Is(err, litert.ErrInvalidFlatbuffer) {
				t.Fatalf("expected ErrInvalidFlatbuffer, got %v", err)
			}
		})
	}
}

func TestReadAssociatedFilesAndLabels(t *testing.T) {
	prefix := []byte("TFL3_DUMMY_MODEL_PREFIX_BYTES_1234567890")
	entries := map[string]string{
		"labels.txt": "background\r\ngoldfish\r\nhawk\r\n",
		"vocab.txt":  "[PAD]\n[UNK]\nhello\n",
		"empty.txt":  "",
	}
	bundled := makeZipTrailer(t, prefix, entries, "subdir/")

	gotBytes, err := litert.ReadAssociatedFilesBytes(bundled)
	if err != nil {
		t.Fatalf("ReadAssociatedFilesBytes: %v", err)
	}
	wantBytes := map[string][]byte{
		"labels.txt": []byte(entries["labels.txt"]),
		"vocab.txt":  []byte(entries["vocab.txt"]),
		"empty.txt":  {},
	}
	if !reflect.DeepEqual(gotBytes, wantBytes) {
		t.Fatalf("ReadAssociatedFilesBytes mismatch: got=%v want=%v", gotBytes, wantBytes)
	}

	tmpPath := filepath.Join(t.TempDir(), "model_with_meta.tflite")
	if wErr := os.WriteFile(tmpPath, bundled, 0o600); wErr != nil {
		t.Fatal(wErr)
	}
	gotFile, err := litert.ReadAssociatedFiles(tmpPath)
	if err != nil {
		t.Fatalf("ReadAssociatedFiles: %v", err)
	}
	if !reflect.DeepEqual(gotFile, wantBytes) {
		t.Fatalf("ReadAssociatedFiles mismatch: got=%v want=%v", gotFile, wantBytes)
	}

	labels, err := litert.ReadLabels(tmpPath, "labels.txt")
	if err != nil {
		t.Fatalf("ReadLabels: %v", err)
	}
	if !slices.Equal(labels, []string{"background", "goldfish", "hawk"}) {
		t.Fatalf("ReadLabels unexpected: %q", labels)
	}

	emptyLabels, err := litert.ReadLabels(tmpPath, "empty.txt")
	if err != nil {
		t.Fatalf("ReadLabels empty: %v", err)
	}
	if len(emptyLabels) != 0 {
		t.Fatalf("expected nil/empty labels, got %q", emptyLabels)
	}

	if _, err := litert.ReadLabels(tmpPath, "missing.txt"); !errors.Is(err, litert.ErrNotFound) {
		t.Fatalf("missing label file: expected ErrNotFound, got %v", err)
	}
	if _, err := litert.ReadAssociatedFilesBytes(prefix); !errors.Is(err, litert.ErrNotFound) {
		t.Fatalf("no zip trailer: expected ErrNotFound, got %v", err)
	}
	if _, err := litert.ReadAssociatedFilesBytes(nil); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("nil buffer: expected ErrInvalidArgument, got %v", err)
	}
	if _, err := litert.ReadAssociatedFiles(""); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("empty path: expected ErrInvalidArgument, got %v", err)
	}
	if _, err := litert.ReadAssociatedFiles(filepath.Join(t.TempDir(), "missing.tflite")); !errors.Is(err, litert.ErrNotFound) {
		t.Fatalf("nonexistent path: expected ErrNotFound, got %v", err)
	}
	if _, err := litert.ReadLabels("", "labels.txt"); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("empty modelPath: expected ErrInvalidArgument, got %v", err)
	}
	if _, err := litert.ReadLabels(tmpPath, ""); !errors.Is(err, litert.ErrInvalidArgument) {
		t.Fatalf("empty labelFileName: expected ErrInvalidArgument, got %v", err)
	}
}

func TestMetadataClosedHandles(t *testing.T) {
	var m *litert.Model
	if _, err := m.AssociatedFile("labels.txt"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nil Model.AssociatedFile: want ErrClosed, got %v", err)
	}
	if _, err := m.ParsedMetadata(); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nil Model.ParsedMetadata: want ErrClosed, got %v", err)
	}

	var e *litert.Engine
	if _, err := e.AssociatedFile("labels.txt"); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nil Engine.AssociatedFile: want ErrClosed, got %v", err)
	}
	if _, err := e.ParsedMetadata(); !errors.Is(err, litert.ErrClosed) {
		t.Fatalf("nil Engine.ParsedMetadata: want ErrClosed, got %v", err)
	}
}

func TestModelAndEngineAssociatedFilesLive(t *testing.T) {
	requireLiveRuntime(t)

	rawModel, err := os.ReadFile(testdataPath(t, "simple_l2_norm.tflite"))
	if err != nil {
		t.Fatal(err)
	}
	bundled := makeZipTrailer(t, rawModel, map[string]string{
		"labels.txt": "alpha\nbeta\ngamma\n",
	})
	bundledPath := filepath.Join(t.TempDir(), "l2_with_labels.tflite")
	if wErr := os.WriteFile(bundledPath, bundled, 0o600); wErr != nil {
		t.Fatal(wErr)
	}

	ctx := context.Background()
	for _, tc := range []struct {
		name string
		open func() (*litert.Engine, error)
	}{
		{
			name: "Open_file",
			open: func() (*litert.Engine, error) {
				return litert.Open(ctx, bundledPath)
			},
		},
		{
			name: "OpenBytes",
			open: func() (*litert.Engine, error) {
				return litert.OpenBytes(ctx, bundled)
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eng, oErr := tc.open()
			if oErr != nil {
				t.Fatalf("open: %v", oErr)
			}
			defer func() { _ = eng.Close() }()

			// Verify inference still works with a ZIP trailer appended.
			inName := eng.DefaultSignature().InputNames()[0]
			inVec := make([]float32, 768)
			inVec[0] = 3.0
			inVec[1] = 4.0
			out, rErr := eng.Run(ctx, litert.Inputs{inName: inVec})
			if rErr != nil {
				t.Fatalf("Run: %v", rErr)
			}
			got, sErr := out.FirstSlice[float32]()
			if sErr != nil || math.Abs(float64(got[0]-0.6)) > 1e-4 {
				t.Fatalf("unexpected Run output: got=%v err=%v", got[0], sErr)
			}

			gotFile, aErr := eng.AssociatedFile("labels.txt")
			if aErr != nil {
				t.Fatalf("Engine.AssociatedFile: %v", aErr)
			}
			if string(gotFile) != "alpha\nbeta\ngamma\n" {
				t.Fatalf("Engine.AssociatedFile = %q", gotFile)
			}
			gotModelFile, mErr := eng.Model().AssociatedFile("labels.txt")
			if mErr != nil || !bytes.Equal(gotModelFile, gotFile) {
				t.Fatalf("Model.AssociatedFile = %q, err=%v", gotModelFile, mErr)
			}
			if _, nfErr := eng.AssociatedFile("nope.txt"); !errors.Is(nfErr, litert.ErrNotFound) {
				t.Fatalf("missing AssociatedFile: want ErrNotFound, got %v", nfErr)
			}
			if _, errArg := eng.AssociatedFile(""); !errors.Is(errArg, litert.ErrInvalidArgument) {
				t.Fatalf("empty AssociatedFile: want ErrInvalidArgument, got %v", errArg)
			}
			if _, pmErr := eng.ParsedMetadata(); !errors.Is(pmErr, litert.ErrNotFound) {
				t.Fatalf("model without TFLITE_METADATA: want ErrNotFound, got %v", pmErr)
			}
			if _, lblErr := eng.Labels(); !errors.Is(lblErr, litert.ErrNotFound) {
				t.Fatalf("Engine.Labels without TFLITE_METADATA: want ErrNotFound, got %v", lblErr)
			}
		})
	}
}

func TestParseContentPropertiesAndMetadataHelpers(t *testing.T) {
	b := newTestFBBuilder()
	flatbuf := b.finish(func() int {
		return b.addTable(4, []fbSlotSpec{
			b.stringSlot(0, "detector_audio"),
			{
				slot:  3,
				width: 4,
				build: func() int {
					return b.addTableVec([]func() int{
						func() int {
							return b.addTable(4, []fbSlotSpec{
								{
									slot:  2,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int {
												// AudioProperties
												return b.addTable(4, []fbSlotSpec{
													b.stringSlot(0, "waveform"),
													{
														slot:  3,
														width: 4,
														build: func() int {
															return b.addTable(2, []fbSlotSpec{
																{slot: 0, width: 1, u8: uint8(litert.ContentAudio)},
																{
																	slot:  1,
																	width: 4,
																	build: func() int {
																		return b.addTable(2, []fbSlotSpec{
																			b.uint32Slot(0, 16000),
																			b.uint32Slot(1, 1),
																		})
																	},
																},
															})
														},
													},
												})
											},
											func() int {
												// FeatureProperties
												return b.addTable(4, []fbSlotSpec{
													b.stringSlot(0, "features"),
													{
														slot:  3,
														width: 4,
														build: func() int {
															return b.addTable(2, []fbSlotSpec{
																{slot: 0, width: 1, u8: uint8(litert.ContentFeature)},
															})
														},
													},
												})
											},
										})
									},
								},
								{
									slot:  3,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int {
												// BoundingBoxProperties + ScoreThresholding
												return b.addTable(7, []fbSlotSpec{
													b.stringSlot(0, "boxes"),
													{
														slot:  3,
														width: 4,
														build: func() int {
															return b.addTable(2, []fbSlotSpec{
																{slot: 0, width: 1, u8: uint8(litert.ContentBoundingBox)},
																{
																	slot:  1,
																	width: 4,
																	build: func() int {
																		return b.addTable(3, []fbSlotSpec{
																			{slot: 0, width: 4, build: func() int { return b.addUint32Vec([]uint32{1, 0, 3, 2}) }},
																			{slot: 1, width: 1, u8: uint8(litert.BoundingBoxBoundaries)},
																			{slot: 2, width: 1, u8: uint8(litert.CoordinatePixel)},
																		})
																	},
																},
															})
														},
													},
													{
														slot:  4,
														width: 4,
														build: func() int {
															return b.addTableVec([]func() int{
																func() int {
																	return b.addTable(2, []fbSlotSpec{
																		{slot: 0, width: 1, u8: 3},
																		{
																			slot:  1,
																			width: 4,
																			build: func() int {
																				return b.addTable(1, []fbSlotSpec{
																					b.float32Slot(0, 0.5),
																				})
																			},
																		},
																	})
																},
															})
														},
													},
													{
														slot:  6,
														width: 4,
														build: func() int {
															return b.addTableVec([]func() int{
																func() int { return b.addAssocFile("labels.txt", "", 2, "") },
															})
														},
													},
												})
											},
										})
									},
								},
							})
						},
					})
				},
			},
		})
	})

	meta, err := litert.ParseModelMetadata(flatbuf)
	if err != nil {
		t.Fatalf("ParseModelMetadata: %v", err)
	}
	if got := meta.Inputs[0].Content; got == nil || got.Type != litert.ContentAudio || got.Audio == nil || got.Audio.SampleRate != 16000 || got.Audio.Channels != 1 {
		t.Fatalf("unexpected AudioProperties: %+v", got)
	}
	if got := meta.Inputs[1].Content; got == nil || got.Type != litert.ContentFeature || got.Type.String() != "FEATURE" {
		t.Fatalf("unexpected FeatureProperties: %+v", got)
	}
	bb := meta.Outputs[0].Content
	if bb == nil || bb.Type != litert.ContentBoundingBox || bb.BoundingBox == nil ||
		!slices.Equal(bb.BoundingBox.Index, []uint32{1, 0, 3, 2}) ||
		bb.BoundingBox.Type != litert.BoundingBoxBoundaries ||
		bb.BoundingBox.CoordinateType != litert.CoordinatePixel {
		t.Fatalf("unexpected BoundingBoxProperties: %+v", bb)
	}
	if meta.Outputs[0].ScoreThresholding == nil || meta.Outputs[0].ScoreThresholding.GlobalThreshold != 0.5 {
		t.Fatalf("unexpected output ScoreThresholding: %+v", meta.Outputs[0].ScoreThresholding)
	}

	// Query helpers before and after hydrating associated file data.
	if _, ok := meta.Labels(); ok {
		t.Fatal("expected Labels() false before hydration")
	}
	meta.Outputs[0].AssociatedFiles[0].Data = []byte(" person \r\n car\n")
	labels, ok := meta.OutputLabels(0)
	if !ok || !slices.Equal(labels, []string{"person", "car"}) {
		t.Fatalf("OutputLabels(0) = %q, %v", labels, ok)
	}
	if allLabels, ok := meta.Labels(); !ok || !slices.Equal(allLabels, []string{"person", "car"}) {
		t.Fatalf("Labels() = %q, %v", allLabels, ok)
	}
	if af, ok := meta.AssociatedFileByType("TENSOR_AXIS_LABELS"); !ok || af.Name != "labels.txt" {
		t.Fatalf("AssociatedFileByType = %+v, %v", af, ok)
	}
	if _, ok := meta.AssociatedFileByType("VOCABULARY"); ok {
		t.Fatal("unexpected VOCABULARY match")
	}

	// Stringer coverage.
	if litert.ColorSpaceGrayscale.String() != "GRAYSCALE" ||
		litert.BoundingBoxUpperLeft.String() != "UPPER_LEFT" ||
		litert.CoordinateRatio.String() != "RATIO" ||
		litert.ContentImage.String() != "IMAGE" {
		t.Fatal("unexpected metadata enum String() values")
	}
}

func TestParseModelMetadataMalformedUint32Vec(t *testing.T) {
	b := newTestFBBuilder()
	out := b.finish(func() int {
		return b.addTable(4, []fbSlotSpec{
			{
				slot:  3,
				width: 4,
				build: func() int {
					return b.addTableVec([]func() int{
						func() int {
							return b.addTable(4, []fbSlotSpec{
								{
									slot:  3,
									width: 4,
									build: func() int {
										return b.addTableVec([]func() int{
											func() int {
												return b.addTable(4, []fbSlotSpec{
													{
														slot:  3,
														width: 4,
														build: func() int {
															return b.addTable(2, []fbSlotSpec{
																{slot: 0, width: 1, u8: uint8(litert.ContentBoundingBox)},
																{
																	slot:  1,
																	width: 4,
																	build: func() int {
																		return b.addTable(1, []fbSlotSpec{
																			{slot: 0, width: 4, build: func() int { return b.addUint32Vec([]uint32{1}) }},
																		})
																	},
																},
															})
														},
													},
												})
											},
										})
									},
								},
							})
						},
					})
				},
			},
		})
	})
	binary.LittleEndian.PutUint32(out[len(out)-8:len(out)-4], 0x7fffffff)
	if _, err := litert.ParseModelMetadata(out); !errors.Is(err, litert.ErrInvalidFlatbuffer) {
		t.Fatalf("expected ErrInvalidFlatbuffer for corrupt uint32Vec, got %v", err)
	}
}

func buildTestDetectorMetadataFB() []byte {
	b := newTestFBBuilderWithID("V001")
	return b.finish(func() int {
		return b.addTable(3, []fbSlotSpec{
			{slot: 0, width: 4, build: func() int { return b.addString("1.0.0") }},
			{
				slot:  1,
				width: 4,
				build: func() int {
					return b.addTable(1, []fbSlotSpec{
						{
							slot:  0,
							width: 4,
							build: func() int {
								return b.addTable(1, []fbSlotSpec{
									{
										slot:  0,
										width: 4,
										build: func() int {
											return b.addTableVec([]func() int{
												func() int {
													return b.addTable(4, []fbSlotSpec{
														b.float32Slot(0, 0.25),
														b.float32Slot(1, 0.50),
														b.float32Slot(2, 0.20),
														b.float32Slot(3, 0.40),
													})
												},
												func() int {
													return b.addTable(4, []fbSlotSpec{
														b.float32Slot(0, 0.75),
														b.float32Slot(1, 0.30),
														b.float32Slot(2, 0.10),
														b.float32Slot(3, 0.20),
													})
												},
											})
										},
									},
								})
							},
						},
					})
				},
			},
			{
				slot:  2,
				width: 4,
				build: func() int {
					return b.addTable(12, []fbSlotSpec{
						b.uint32Slot(0, 90),  // num_classes
						b.uint32Slot(1, 2),   // num_boxes
						b.uint32Slot(2, 4),   // num_coords
						b.uint32Slot(3, 4),   // keypoint_coord_offset
						b.uint32Slot(4, 0),   // num_keypoints
						b.uint32Slot(5, 2),   // num_values_per_keypoint
						b.float32Slot(6, 10), // x_scale
						b.float32Slot(7, 10), // y_scale
						b.float32Slot(8, 5),  // w_scale
						b.float32Slot(9, 5),  // h_scale
						{slot: 10, width: 1, u8: 1},
						{slot: 11, width: 1, u8: 1},
					})
				},
			},
		})
	})
}

func TestParseDetectorMetadataAndCustomMetadata(t *testing.T) {
	detFB := buildTestDetectorMetadataFB()

	det, err := litert.ParseDetectorMetadata(detFB)
	if err != nil {
		t.Fatalf("ParseDetectorMetadata: %v", err)
	}
	if det.MinParserVer != "1.0.0" {
		t.Fatalf("MinParserVer = %q, want 1.0.0", det.MinParserVer)
	}
	wantAnchors := []litert.FixedAnchor{
		{XCenter: 0.25, YCenter: 0.50, Width: 0.20, Height: 0.40},
		{XCenter: 0.75, YCenter: 0.30, Width: 0.10, Height: 0.20},
	}
	if !reflect.DeepEqual(det.Anchors, wantAnchors) {
		t.Fatalf("Anchors = %+v, want %+v", det.Anchors, wantAnchors)
	}
	wantDec := &litert.TensorsDecodingOptions{
		NumClasses:                90,
		NumBoxes:                  2,
		NumCoords:                 4,
		KeypointCoordOffset:       4,
		NumKeypoints:              0,
		NumValuesPerKeypoint:      2,
		XScale:                    10,
		YScale:                    10,
		WScale:                    5,
		HScale:                    5,
		ApplyExponentialOnBoxSize: true,
		SigmoidScore:              true,
	}
	if !reflect.DeepEqual(det.Decoding, wantDec) {
		t.Fatalf("Decoding = %+v, want %+v", det.Decoding, wantDec)
	}

	// Embed inside M001 SubGraphMetadata.custom_metadata (slot 9).
	mb := newTestFBBuilder()
	modelFB := mb.finish(func() int {
		return mb.addTable(4, []fbSlotSpec{
			{slot: 0, width: 4, build: func() int { return mb.addString("ObjectDetector") }},
			{
				slot:  3,
				width: 4,
				build: func() int {
					return mb.addTableVec([]func() int{
						func() int {
							return mb.addTable(10, []fbSlotSpec{
								{
									slot:  9,
									width: 4,
									build: func() int {
										return mb.addTableVec([]func() int{
											func() int {
												return mb.addTable(2, []fbSlotSpec{
													{slot: 0, width: 4, build: func() int { return mb.addString("OTHER_META") }},
													{slot: 1, width: 4, build: func() int { return mb.addByteVec([]byte{1, 2, 3}) }},
												})
											},
											func() int {
												return mb.addTable(2, []fbSlotSpec{
													{slot: 0, width: 4, build: func() int { return mb.addString("DETECTOR_METADATA") }},
													{slot: 1, width: 4, build: func() int { return mb.addByteVec(detFB) }},
												})
											},
										})
									},
								},
							})
						},
					})
				},
			},
		})
	})

	meta, err := litert.ParseModelMetadata(modelFB)
	if err != nil {
		t.Fatalf("ParseModelMetadata with custom_metadata: %v", err)
	}
	if len(meta.CustomMetadata) != 2 || meta.CustomMetadata[0].Name != "OTHER_META" || !bytes.Equal(meta.CustomMetadata[0].Data, []byte{1, 2, 3}) {
		t.Fatalf("unexpected CustomMetadata: %+v", meta.CustomMetadata)
	}
	if meta.Detector == nil || !reflect.DeepEqual(meta.Detector.Anchors, wantAnchors) || !reflect.DeepEqual(meta.Detector.Decoding, wantDec) {
		t.Fatalf("unexpected embedded Detector metadata: %+v", meta.Detector)
	}
}

func TestParseDetectorMetadataMalformed(t *testing.T) {
	cases := []struct {
		name string
		raw  []byte
	}{
		{"empty", nil},
		{"short", []byte("V001")},
		{"wrong_id", []byte{0x0c, 0, 0, 0, 'M', '0', '0', '1', 0, 0, 0, 0}},
		{"root_oob", []byte{0xff, 0xff, 0, 0, 'V', '0', '0', '1', 0, 0, 0, 0}},
		{"root_too_small", []byte{0x04, 0, 0, 0, 'V', '0', '0', '1', 0, 0, 0, 0}},
	}
	for _, tc := range cases {
		if _, err := litert.ParseDetectorMetadata(tc.raw); !errors.Is(err, litert.ErrInvalidFlatbuffer) {
			t.Errorf("%s: expected ErrInvalidFlatbuffer, got %v", tc.name, err)
		}
	}

	// Corrupt embedded DETECTOR_METADATA payload inside valid M001 must fail cleanly.
	mb := newTestFBBuilder()
	badModel := mb.finish(func() int {
		return mb.addTable(4, []fbSlotSpec{
			{
				slot:  3,
				width: 4,
				build: func() int {
					return mb.addTableVec([]func() int{
						func() int {
							return mb.addTable(10, []fbSlotSpec{
								{
									slot:  9,
									width: 4,
									build: func() int {
										return mb.addTableVec([]func() int{
											func() int {
												return mb.addTable(2, []fbSlotSpec{
													{slot: 0, width: 4, build: func() int { return mb.addString("DETECTOR_METADATA") }},
													{slot: 1, width: 4, build: func() int { return mb.addByteVec([]byte("not-a-v001-flatbuffer")) }},
												})
											},
										})
									},
								},
							})
						},
					})
				},
			},
		})
	})
	if _, err := litert.ParseModelMetadata(badModel); !errors.Is(err, litert.ErrInvalidFlatbuffer) {
		t.Fatalf("expected ErrInvalidFlatbuffer for corrupt embedded DETECTOR_METADATA, got %v", err)
	}
}
