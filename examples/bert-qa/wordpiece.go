package main

import (
	"bufio"
	"cmp"
	"fmt"
	"io"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	defaultMaxQueryTokens = 64
	defaultNBestSize      = 20
	maxWordPieceChars     = 200
)

type vocab struct {
	tokenToID map[string]int32
	padID     int32
	unkID     int32
	clsID     int32
	sepID     int32
}

type textToken struct {
	id        int32
	origStart int
	origEnd   int
}

type qaFeature struct {
	inputIDs      []int32
	inputMask     []int32
	segmentIDs    []int32
	docTokenStart int
	docTokenEnd   int
	docByteStart  []int
	docByteEnd    []int
}

type answer struct {
	Text      string
	Score     float32
	Window    int
	ByteStart int
	ByteEnd   int
}

// parseVocab reads a newline-delimited WordPiece vocabulary and resolves the
// required BERT special tokens ([PAD], [UNK], [CLS], [SEP]).
func parseVocab(r io.Reader) (*vocab, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)

	tokToID := make(map[string]int32, 32768)
	var idx int32
	for sc.Scan() {
		line := strings.TrimSuffix(sc.Text(), "\r")
		if _, exists := tokToID[line]; !exists && line != "" {
			tokToID[line] = idx
		}
		idx++
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read vocabulary: %w", err)
	}

	v := &vocab{tokenToID: tokToID}
	required := []struct {
		tok string
		dst *int32
	}{
		{tok: "[PAD]", dst: &v.padID},
		{tok: "[UNK]", dst: &v.unkID},
		{tok: "[CLS]", dst: &v.clsID},
		{tok: "[SEP]", dst: &v.sepID},
	}
	for _, req := range required {
		id, ok := tokToID[req.tok]
		if !ok {
			return nil, fmt.Errorf("vocabulary missing required token %q", req.tok)
		}
		*req.dst = id
	}
	return v, nil
}

// tokenize runs basic whitespace/punctuation/CJK splitting, lowercasing,
// accent folding, and greedy WordPiece subword encoding while preserving
// byte offsets into the original text.
func tokenize(v *vocab, text string) []textToken {
	var tokens []textToken
	iterBasicSubTokens(text, func(sub string, origStart, origEnd int) {
		norm := normalizeWordPieceToken(sub)
		if norm == "" {
			return
		}
		tokens = appendWordPiece(tokens, v, norm, origStart, origEnd)
	})
	return tokens
}

// iterBasicSubTokens splits text on BERT whitespace, control characters,
// punctuation, and CJK ideographs, invoking fn with each basic token and its
// [origStart, origEnd) byte range in text.
func iterBasicSubTokens(text string, fn func(sub string, origStart, origEnd int)) {
	tokStart := -1
	for i := 0; i < len(text); {
		r, w := utf8.DecodeRuneInString(text[i:])
		switch {
		case isBERTWhitespace(r) || isBERTControl(r):
			if tokStart >= 0 {
				fn(text[tokStart:i], tokStart, i)
				tokStart = -1
			}
		case isBERTPunctuation(r) || isCJK(r):
			if tokStart >= 0 {
				fn(text[tokStart:i], tokStart, i)
				tokStart = -1
			}
			fn(text[i:i+w], i, i+w)
		default:
			if tokStart < 0 {
				tokStart = i
			}
		}
		i += w
	}
	if tokStart >= 0 {
		fn(text[tokStart:], tokStart, len(text))
	}
}

// normalizeWordPieceToken removes control characters and combining marks,
// lowercases runes, and folds common accented Latin letters to ASCII.
func normalizeWordPieceToken(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if isBERTControl(r) || unicode.Is(unicode.Mn, r) {
			continue
		}
		b.WriteRune(foldLatinRune(unicode.ToLower(r)))
	}
	return b.String()
}

// appendWordPiece greedily splits norm into longest-matching vocabulary
// subwords (prefixing continuation pieces with "##"), emitting [UNK] if norm
// exceeds maxWordPieceChars or contains an unmatchable segment.
func appendWordPiece(dst []textToken, v *vocab, norm string, origStart, origEnd int) []textToken {
	if utf8.RuneCountInString(norm) > maxWordPieceChars {
		return append(dst, textToken{id: v.unkID, origStart: origStart, origEnd: origEnd})
	}

	var subIDs []int32
	for start := 0; start < len(norm); {
		end := len(norm)
		var matchedID int32
		found := false

		for end > start {
			substr := norm[start:end]
			if start > 0 {
				substr = "##" + substr
			}
			if id, ok := v.tokenToID[substr]; ok {
				matchedID = id
				found = true
				break
			}
			_, w := utf8.DecodeLastRuneInString(norm[:end])
			end -= w
		}
		if !found {
			return append(dst, textToken{id: v.unkID, origStart: origStart, origEnd: origEnd})
		}
		subIDs = append(subIDs, matchedID)
		start = end
	}

	for _, id := range subIDs {
		dst = append(dst, textToken{id: id, origStart: origStart, origEnd: origEnd})
	}
	return dst
}

// buildFeatures truncates queryTokens if needed and slices docTokens into
// overlapping sliding windows of width seqLen advancing by docStride.
func buildFeatures(v *vocab, queryTokens, docTokens []textToken, seqLen, maxQueryLen, docStride int) ([]qaFeature, error) {
	if seqLen < 8 {
		return nil, fmt.Errorf("sequence length %d too small (need >= 8)", seqLen)
	}
	if maxQueryLen <= 0 {
		maxQueryLen = defaultMaxQueryTokens
	}
	maxQueryCap := min(maxQueryLen, seqLen-4)
	if len(queryTokens) > maxQueryCap {
		queryTokens = queryTokens[:maxQueryCap]
	}

	maxDocPerWin := seqLen - len(queryTokens) - 3
	if docStride <= 0 || docStride > maxDocPerWin {
		docStride = maxDocPerWin
	}

	if len(docTokens) == 0 {
		return []qaFeature{packWindow(v, queryTokens, nil, seqLen)}, nil
	}

	var features []qaFeature
	for offset := 0; offset < len(docTokens); {
		end := min(offset+maxDocPerWin, len(docTokens))
		features = append(features, packWindow(v, queryTokens, docTokens[offset:end], seqLen))
		if end == len(docTokens) {
			break
		}
		offset += docStride
	}
	return features, nil
}

// packWindow assembles one fixed-length BERT QA input sequence
// ("[CLS] query [SEP] doc [SEP] [PAD]...") along with attention masks,
// segment IDs, and per-token source byte offsets.
func packWindow(v *vocab, queryTokens, docSlice []textToken, seqLen int) qaFeature {
	feat := qaFeature{
		inputIDs:     make([]int32, seqLen),
		inputMask:    make([]int32, seqLen),
		segmentIDs:   make([]int32, seqLen),
		docByteStart: make([]int, seqLen),
		docByteEnd:   make([]int, seqLen),
	}
	for i := range seqLen {
		feat.inputIDs[i] = v.padID
		feat.docByteStart[i] = -1
		feat.docByteEnd[i] = -1
	}

	pos := 0
	feat.inputIDs[pos] = v.clsID
	feat.inputMask[pos] = 1
	feat.segmentIDs[pos] = 0
	pos++

	for _, qt := range queryTokens {
		feat.inputIDs[pos] = qt.id
		feat.inputMask[pos] = 1
		feat.segmentIDs[pos] = 0
		pos++
	}

	feat.inputIDs[pos] = v.sepID
	feat.inputMask[pos] = 1
	feat.segmentIDs[pos] = 0
	pos++

	feat.docTokenStart = pos
	for _, dt := range docSlice {
		feat.inputIDs[pos] = dt.id
		feat.inputMask[pos] = 1
		feat.segmentIDs[pos] = 1
		feat.docByteStart[pos] = dt.origStart
		feat.docByteEnd[pos] = dt.origEnd
		pos++
	}
	feat.docTokenEnd = pos

	feat.inputIDs[pos] = v.sepID
	feat.inputMask[pos] = 1
	feat.segmentIDs[pos] = 1
	return feat
}

// collectWindowCandidates pairs the top nBest start and end logit positions
// inside a window's document span, filters invalid or over-length spans, and
// slices the corresponding raw text from docText.
func collectWindowCandidates(
	feat qaFeature,
	docText string,
	startLogits []float32,
	endLogits []float32,
	windowIdx int,
	maxAnswerLen int,
	nBest int,
) []answer {
	if feat.docTokenEnd <= feat.docTokenStart ||
		len(startLogits) < feat.docTokenEnd ||
		len(endLogits) < feat.docTokenEnd {
		return nil
	}
	if maxAnswerLen <= 0 {
		maxAnswerLen = 30
	}
	if nBest <= 0 {
		nBest = defaultNBestSize
	}

	starts := topNLogitIndices(startLogits, feat.docTokenStart, feat.docTokenEnd, nBest)
	ends := topNLogitIndices(endLogits, feat.docTokenStart, feat.docTokenEnd, nBest)

	var candidates []answer
	for _, s := range starts {
		bStart := feat.docByteStart[s]
		if bStart < 0 {
			continue
		}
		for _, e := range ends {
			if e < s || e-s+1 > maxAnswerLen {
				continue
			}
			bEnd := feat.docByteEnd[e]
			if bEnd <= bStart || bEnd > len(docText) {
				continue
			}
			text := strings.TrimSpace(docText[bStart:bEnd])
			if text == "" {
				continue
			}
			candidates = append(candidates, answer{
				Text:      text,
				Score:     startLogits[s] + endLogits[e],
				Window:    windowIdx,
				ByteStart: bStart,
				ByteEnd:   bEnd,
			})
		}
	}
	return candidates
}

// topNLogitIndices returns up to n indices in [lo, hi) ordered by descending
// logit value, breaking ties by lowest index.
func topNLogitIndices(logits []float32, lo, hi, n int) []int {
	if hi <= lo || n <= 0 {
		return nil
	}
	indices := make([]int, 0, hi-lo)
	for i := lo; i < hi; i++ {
		indices = append(indices, i)
	}
	slices.SortFunc(indices, func(a, b int) int {
		if c := cmp.Compare(logits[b], logits[a]); c != 0 {
			return c
		}
		return cmp.Compare(a, b)
	})
	if len(indices) > n {
		return indices[:n]
	}
	return indices
}

// rankAnswers sorts candidate spans by descending score (then shorter length
// and earlier byte offset) and returns up to topK case-insensitively unique
// answer strings.
func rankAnswers(candidates []answer, topK int) []answer {
	if len(candidates) == 0 || topK <= 0 {
		return nil
	}
	sorted := slices.Clone(candidates)
	slices.SortFunc(sorted, func(a, b answer) int {
		if c := cmp.Compare(b.Score, a.Score); c != 0 {
			return c
		}
		if c := cmp.Compare(a.ByteEnd-a.ByteStart, b.ByteEnd-b.ByteStart); c != 0 {
			return c
		}
		return cmp.Compare(a.ByteStart, b.ByteStart)
	})

	seen := make(map[string]struct{}, topK)
	out := make([]answer, 0, min(topK, len(sorted)))
	for _, cand := range sorted {
		key := strings.ToLower(cand.Text)
		if _, exists := seen[key]; exists {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, cand)
		if len(out) == topK {
			break
		}
	}
	return out
}

// isBERTWhitespace reports whether r is treated as a token-separating space
// under BERT basic tokenization.
func isBERTWhitespace(r rune) bool {
	return r == ' ' || r == '\t' || r == '\n' || r == '\r' || unicode.Is(unicode.Zs, r)
}

// isBERTControl reports whether r is a control or format character stripped
// during BERT text cleaning (preserving tab, LF, and CR as whitespace).
func isBERTControl(r rune) bool {
	if r == 0 || r == '\ufffd' {
		return true
	}
	if r == '\t' || r == '\n' || r == '\r' {
		return false
	}
	return unicode.IsControl(r) || unicode.Is(unicode.Cf, r)
}

// isBERTPunctuation reports whether r is ASCII or Unicode punctuation split
// into its own basic token.
func isBERTPunctuation(r rune) bool {
	if (r >= 33 && r <= 47) ||
		(r >= 58 && r <= 64) ||
		(r >= 91 && r <= 96) ||
		(r >= 123 && r <= 126) {
		return true
	}
	return unicode.IsPunct(r)
}

// isCJK reports whether r lies in a Unicode CJK ideograph block tokenized
// one rune at a time.
func isCJK(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) ||
		(r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0x20000 && r <= 0x2A6DF) ||
		(r >= 0x2A700 && r <= 0x2B73F) ||
		(r >= 0x2B740 && r <= 0x2B81F) ||
		(r >= 0x2B820 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) ||
		(r >= 0x2F800 && r <= 0x2FA1F)
}

// foldLatinRune maps common lowercased accented Latin letters to their base
// ASCII equivalents for uncased WordPiece matching.
func foldLatinRune(r rune) rune {
	switch r {
	case 'à', 'á', 'â', 'ã', 'ä', 'å':
		return 'a'
	case 'ç':
		return 'c'
	case 'è', 'é', 'ê', 'ë':
		return 'e'
	case 'ì', 'í', 'î', 'ï':
		return 'i'
	case 'ñ':
		return 'n'
	case 'ò', 'ó', 'ô', 'õ', 'ö', 'ø':
		return 'o'
	case 'ù', 'ú', 'û', 'ü':
		return 'u'
	case 'ý', 'ÿ':
		return 'y'
	default:
		return r
	}
}
