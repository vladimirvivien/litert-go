package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func buildTestVocab(t *testing.T) *vocab {
	t.Helper()
	raw := strings.Join([]string{
		"[PAD]",
		"[UNK]",
		"[CLS]",
		"[SEP]",
		"where",
		"is",
		"the",
		"cafe",
		"nautilus",
		"-",
		"7",
		"in",
		"lisbon",
		",",
		"portugal",
		".",
		"un",
		"##break",
		"##able",
		"city",
		"one",
		"two",
		"three",
		"four",
		"five",
		"six",
		"seven",
		"eight",
		"nine",
		"ten",
	}, "\r\n") + "\r\n"

	v, err := parseVocab(strings.NewReader(raw))
	if err != nil {
		t.Fatalf("parseVocab: %v", err)
	}
	return v
}

func TestParseVocabErrors(t *testing.T) {
	if _, err := parseVocab(strings.NewReader("[PAD]\n[UNK]\n[CLS]\n")); err == nil {
		t.Fatal("expected error when [SEP] is missing")
	}
}

func TestWordPieceTokenize(t *testing.T) {
	v := buildTestVocab(t)
	text := "Café Nautilus-7 in Lisbon, unbreakable unknownword."
	toks := tokenize(v, text)

	want := []struct {
		id   int32
		orig string
	}{
		{id: v.tokenToID["cafe"], orig: "Café"},
		{id: v.tokenToID["nautilus"], orig: "Nautilus"},
		{id: v.tokenToID["-"], orig: "-"},
		{id: v.tokenToID["7"], orig: "7"},
		{id: v.tokenToID["in"], orig: "in"},
		{id: v.tokenToID["lisbon"], orig: "Lisbon"},
		{id: v.tokenToID[","], orig: ","},
		{id: v.tokenToID["un"], orig: "unbreakable"},
		{id: v.tokenToID["##break"], orig: "unbreakable"},
		{id: v.tokenToID["##able"], orig: "unbreakable"},
		{id: v.unkID, orig: "unknownword"},
		{id: v.tokenToID["."], orig: "."},
	}
	if len(toks) != len(want) {
		t.Fatalf("got %d tokens, want %d", len(toks), len(want))
	}
	for i, w := range want {
		if toks[i].id != w.id {
			t.Errorf("tok[%d] id = %d, want %d (%q)", i, toks[i].id, w.id, w.orig)
		}
		gotOrig := text[toks[i].origStart:toks[i].origEnd]
		if gotOrig != w.orig {
			t.Errorf("tok[%d] orig = %q, want %q", i, gotOrig, w.orig)
		}
	}
}

func TestBuildFeaturesSlidingWindow(t *testing.T) {
	v := buildTestVocab(t)
	query := tokenize(v, "Where is city")
	doc := tokenize(v, "one two three four five six seven eight nine ten")

	// seqLen=12, query=3 -> maxDocPerWin = 12 - 3 - 3 = 6; stride = 4.
	feats, err := buildFeatures(v, query, doc, 12, 64, 4)
	if err != nil {
		t.Fatalf("buildFeatures: %v", err)
	}
	if len(feats) != 2 {
		t.Fatalf("got %d windows, want 2", len(feats))
	}

	f0 := feats[0]
	if f0.inputIDs[0] != v.clsID || f0.segmentIDs[0] != 0 || f0.inputMask[0] != 1 {
		t.Errorf("bad [CLS] header in window 0: id=%d mask=%d seg=%d", f0.inputIDs[0], f0.inputMask[0], f0.segmentIDs[0])
	}
	if f0.docTokenStart != 5 || f0.docTokenEnd != 11 {
		t.Errorf("window 0 doc range = [%d,%d), want [5,11)", f0.docTokenStart, f0.docTokenEnd)
	}
	if f0.inputIDs[11] != v.sepID || f0.segmentIDs[11] != 1 || f0.inputMask[11] != 1 {
		t.Errorf("bad trailing [SEP] in window 0: id=%d mask=%d seg=%d", f0.inputIDs[11], f0.inputMask[11], f0.segmentIDs[11])
	}
	for i := range f0.docTokenStart {
		if f0.docByteStart[i] != -1 || f0.docByteEnd[i] != -1 {
			t.Errorf("non-doc position %d has non-negative offsets (%d, %d)", i, f0.docByteStart[i], f0.docByteEnd[i])
		}
	}

	// Second window starts at doc index 4 ("five") through index 9 ("ten") -> 6 tokens + padding? Wait 4..9 = 6 tokens, fits exact.
	f1 := feats[1]
	if f1.inputIDs[f1.docTokenStart] != v.tokenToID["five"] {
		t.Errorf("window 1 first doc token = %d, want %d ('five')", f1.inputIDs[f1.docTokenStart], v.tokenToID["five"])
	}
	if f1.inputIDs[f1.docTokenEnd-1] != v.tokenToID["ten"] {
		t.Errorf("window 1 last doc token = %d, want %d ('ten')", f1.inputIDs[f1.docTokenEnd-1], v.tokenToID["ten"])
	}
}

func TestCollectAndRankAnswers(t *testing.T) {
	v := buildTestVocab(t)
	docText := "The Nautilus-7 sailed near Lisbon, Portugal."
	query := tokenize(v, "Where is city")
	doc := tokenize(v, docText)

	feats, err := buildFeatures(v, query, doc, 24, 64, 128)
	if err != nil {
		t.Fatalf("buildFeatures: %v", err)
	}
	f0 := feats[0]

	startLogits := make([]float32, 24)
	endLogits := make([]float32, 24)
	// Put misleading huge logits on [CLS] and query token to verify only passage tokens are scored.
	startLogits[0] = 99
	endLogits[1] = 99
	// Passage tokens: [0:"The", 1:"Nautilus", 2:"-", 3:"7", 4:"sailed"(UNK), 5:"near"(UNK), 6:"Lisbon", 7:",", 8:"Portugal", 9:"."]
	lisbonPos := f0.docTokenStart + 6
	startLogits[lisbonPos] = 8.5
	endLogits[lisbonPos] = 9.0

	nautStart := f0.docTokenStart + 1
	nautEnd := f0.docTokenStart + 3
	startLogits[nautStart] = 6.0
	endLogits[nautEnd] = 6.5

	cands := collectWindowCandidates(f0, docText, startLogits, endLogits, 0, 5, 10)
	// Add a duplicate case variant with lower score across window 1 to verify dedup.
	cands = append(cands, answer{Text: "lisbon", Score: 10.0, Window: 1, ByteStart: 0, ByteEnd: 6})

	ranked := rankAnswers(cands, 2)
	if len(ranked) != 2 {
		t.Fatalf("got %d ranked answers, want 2", len(ranked))
	}
	if ranked[0].Text != "Lisbon" || ranked[0].Score != 17.5 {
		t.Errorf("top answer = %+v, want Text=\"Lisbon\" Score=17.5", ranked[0])
	}
	if ranked[1].Text != "Nautilus-7" || ranked[1].Score != 12.5 {
		t.Errorf("second answer = %+v, want Text=\"Nautilus-7\" Score=12.5", ranked[1])
	}
}

func TestLoadSourceLocalAndHTTP(t *testing.T) {
	ctx := context.Background()
	tmpDir := t.TempDir()

	txtPath := filepath.Join(tmpDir, "note.txt")
	if err := os.WriteFile(txtPath, []byte("Hello\r\n\tworld   from  file.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gotTxt, err := loadSource(ctx, txtPath)
	if err != nil {
		t.Fatalf("loadSource txt: %v", err)
	}
	if gotTxt != "Hello world from file." {
		t.Errorf("gotTxt = %q", gotTxt)
	}

	htmlBody := `<!doctype html><html><head>
<style>.hidden { display: none; }</style>
<script>const x = 1 < 2; console.log("</faketag>");</script>
</head><body>
<!-- hidden comment -->
<noscript>Enable JS</noscript>
<svg><text>Ignored SVG</text></svg>
<h1>Meridian &amp; Co.</h1>
<img src="chart>1.png" alt="ignored" />
<p>Quarter revenue reached &#36;3.84 billion.</p>
</body></html>`

	htmlPath := filepath.Join(tmpDir, "page.html")
	if wErr := os.WriteFile(htmlPath, []byte(htmlBody), 0o644); wErr != nil {
		t.Fatal(wErr)
	}
	gotHTML, err := loadSource(ctx, htmlPath)
	if err != nil {
		t.Fatalf("loadSource html file: %v", err)
	}
	wantHTML := "Meridian & Co. Quarter revenue reached $3.84 billion."
	if gotHTML != wantHTML {
		t.Errorf("gotHTML = %q, want %q", gotHTML, wantHTML)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/article":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte(htmlBody))
		case "/plain":
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("  Plain   remote text.  "))
		case "/empty":
			w.Header().Set("Content-Type", "text/plain")
			_, _ = w.Write([]byte("   \n\t  "))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	gotHTTPHTML, err := loadSource(ctx, srv.URL+"/article")
	if err != nil {
		t.Fatalf("loadSource HTTP html: %v", err)
	}
	if gotHTTPHTML != wantHTML {
		t.Errorf("gotHTTPHTML = %q, want %q", gotHTTPHTML, wantHTML)
	}

	gotPlain, err := loadSource(ctx, srv.URL+"/plain")
	if err != nil {
		t.Fatalf("loadSource HTTP plain: %v", err)
	}
	if gotPlain != "Plain remote text." {
		t.Errorf("gotPlain = %q", gotPlain)
	}

	if _, err := loadSource(ctx, srv.URL+"/empty"); err == nil {
		t.Error("expected error for empty HTTP document")
	}
	if _, err := loadSource(ctx, srv.URL+"/missing"); err == nil {
		t.Error("expected error for 404 HTTP document")
	}
}

func TestLoadModelVocabSibling(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "mobilebert_qa.tflite")
	if err := os.WriteFile(modelPath, []byte("stub"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := loadModelVocab(nil, modelPath, ""); err == nil {
		t.Fatal("expected error when sibling vocab.txt does not exist")
	}

	vocabPath := filepath.Join(dir, "vocab.txt")
	if err := os.WriteFile(vocabPath, []byte("[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := loadModelVocab(nil, modelPath, "")
	if err != nil {
		t.Fatalf("loadModelVocab sibling fallback: %v", err)
	}
	if _, ok := v.tokenToID["hello"]; !ok {
		t.Fatal("loaded vocab missing 'hello'")
	}
}

func TestSampleDocuments(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		file string
		want string
	}{
		{file: "tech.txt", want: "Nadia Okafor"},
		{file: "finance.txt", want: "$3.84 billion"},
		{file: "world_affairs.txt", want: "Rotterdam"},
		{file: "science.txt", want: "6,420 meters"},
		{file: "history_culture.txt", want: "Elena Vasconcelos"},
	}
	for _, tc := range cases {
		path := filepath.Join("samples", tc.file)
		text, err := loadSource(ctx, path)
		if err != nil {
			t.Fatalf("loadSource(%s): %v", path, err)
		}
		if !strings.Contains(text, tc.want) {
			t.Errorf("%s missing expected text %q", tc.file, tc.want)
		}
	}
}
