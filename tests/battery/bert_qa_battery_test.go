package battery_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

// TestBatteryBERTQAWordPieceE2E downloads Google's official MobileBERT SQuAD
// model and WordPiece vocab.txt into the ephemeral battery workspace, validates
// the multi-input / reversed-output signature through pkg/litert directly, and
// exercises the compiled examples/bert-qa CLI across local documents, explicit
// -vocab resolution, and a multi-window HTML document served over local HTTP.
func TestBatteryBERTQAWordPieceE2E(t *testing.T) {
	libDir := requireBatteryRuntime(t)
	assertNoLeakedHandles(t)

	qaDir := downloadAndExtractZIP(t, modelMobileBERTQAZIP)
	modelPath := filepath.Join(qaDir, "mobilebert_float_20191023.tflite")
	vocabPath := filepath.Join(qaDir, "vocab.txt")
	if _, err := os.Stat(modelPath); err != nil {
		t.Fatalf("expected extracted MobileBERT model at %q: %v", modelPath, err)
	}
	if _, err := os.Stat(vocabPath); err != nil {
		t.Fatalf("expected extracted vocab.txt at %q: %v", vocabPath, err)
	}

	ctx := t.Context()

	// 1. Direct runtime validation of MobileBERT QA signature & runner execution.
	eng, err := litert.Open(ctx, modelPath,
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
		litert.WithLogSeverity(litert.LogWarning),
	)
	if err != nil {
		t.Fatalf("litert.Open(MobileBERT QA): %v", err)
	}
	defer func() {
		if cErr := eng.Close(); cErr != nil {
			t.Errorf("eng.Close: %v", cErr)
		}
	}()

	sig := eng.DefaultSignature()
	if sig == nil {
		t.Fatal("expected non-nil default signature")
	}
	if len(sig.Inputs()) != 3 || len(sig.Outputs()) != 2 {
		t.Fatalf("unexpected MobileBERT QA signature arity: %d inputs, %d outputs", len(sig.Inputs()), len(sig.Outputs()))
	}
	if _, _, sErr := sig.InputSpec("input_ids"); sErr != nil {
		t.Fatalf("missing input_ids: %v", sErr)
	}
	if _, _, sErr := sig.InputSpec("input_mask"); sErr != nil {
		t.Fatalf("missing input_mask: %v", sErr)
	}
	if _, _, sErr := sig.InputSpec("segment_ids"); sErr != nil {
		t.Fatalf("missing segment_ids: %v", sErr)
	}
	if _, _, sErr := sig.OutputSpec("start_logits"); sErr != nil {
		t.Fatalf("missing start_logits: %v", sErr)
	}
	if _, _, sErr := sig.OutputSpec("end_logits"); sErr != nil {
		t.Fatalf("missing end_logits: %v", sErr)
	}

	runner, err := eng.NewRunner()
	if err != nil {
		t.Fatalf("NewRunner: %v", err)
	}
	defer func() { _ = runner.Close() }()

	// Run one smoke forward pass with minimal [CLS]=101, [SEP]=102 token IDs.
	const seqLen = 384
	ids := make([]int32, seqLen)
	mask := make([]int32, seqLen)
	seg := make([]int32, seqLen)
	ids[0], ids[1], ids[2], ids[3] = 101, 2054, 102, 102
	mask[0], mask[1], mask[2], mask[3] = 1, 1, 1, 1
	seg[3] = 1
	if wErr := runner.InputByName("input_ids").WriteSlice(ids); wErr != nil {
		t.Fatalf("WriteSlice(input_ids): %v", wErr)
	}
	if wErr := runner.InputByName("input_mask").WriteSlice(mask); wErr != nil {
		t.Fatalf("WriteSlice(input_mask): %v", wErr)
	}
	if wErr := runner.InputByName("segment_ids").WriteSlice(seg); wErr != nil {
		t.Fatalf("WriteSlice(segment_ids): %v", wErr)
	}
	if rErr := runner.Run(ctx); rErr != nil {
		t.Fatalf("runner.Run(MobileBERT QA): %v", rErr)
	}
	startLogits, err := runner.OutputByName("start_logits").ReadSlice[float32]()
	if err != nil || len(startLogits) != seqLen {
		t.Fatalf("ReadSlice(start_logits): len=%d err=%v", len(startLogits), err)
	}
	endLogits, err := runner.OutputByName("end_logits").ReadSlice[float32]()
	if err != nil || len(endLogits) != seqLen {
		t.Fatalf("ReadSlice(end_logits): len=%d err=%v", len(endLogits), err)
	}

	// 2. Build and execute the real examples/bert-qa CLI binary.
	binPath := buildExampleBinary(t, "examples/bert-qa")
	root := repoRoot(t)

	runCLI := func(t *testing.T, args ...string) string {
		t.Helper()
		cmd := exec.CommandContext(t.Context(), binPath, args...)
		cmd.Dir = root
		out, runErr := cmd.CombinedOutput()
		if runErr != nil {
			t.Fatalf("bert-qa %v failed: %v\n%s", args, runErr, string(out))
		}
		return string(out)
	}

	t.Run("local_tech_sibling_vocab", func(t *testing.T) {
		out := runCLI(t,
			"-lib", libDir,
			"-model", modelPath,
			"-src", filepath.Join("examples", "bert-qa", "samples", "tech.txt"),
			"-q", "Who is the chief architect of VortexDB 4.2?",
			"-topk", "3",
		)
		if !strings.Contains(out, "Nadia Okafor") {
			t.Fatalf("expected answer 'Nadia Okafor', got:\n%s", out)
		}
	})

	t.Run("local_science_explicit_vocab", func(t *testing.T) {
		out := runCLI(t,
			"-lib", libDir,
			"-model", modelPath,
			"-vocab", vocabPath,
			"-src", filepath.Join("examples", "bert-qa", "samples", "science.txt"),
			"-q", "What was the temperature of the fluid discharged by the basalt vents?",
			"-topk", "3",
		)
		if !strings.Contains(out, "312") {
			t.Fatalf("expected answer containing '312', got:\n%s", out)
		}
	})

	t.Run("http_html_multi_window", func(t *testing.T) {
		// Construct an HTML page exceeding a single 384-token window so bert-qa
		// exercises HTML stripping, entity unescaping, and sliding-window inference.
		var filler strings.Builder
		for i := range 35 {
			fmt.Fprintf(&filler, "<p>Telemetry log entry %d recorded routine atmospheric pressure and steady solar array voltage across outpost stations.</p>\n", i+1)
		}
		htmlDoc := "<!doctype html><html><head><title>Polar Observatory Report</title>" +
			"<style>body { color: #111; }</style><script>var secret = 'ignore-me';</script></head>" +
			"<body><!-- hidden comment -->" +
			filler.String() +
			"<article><h2>Field Dispatch</h2><p>During the winter expedition at Aurora Station, " +
			"lead glaciologist Dr. Elena Alvarez calibrated the deep ice radar &amp; recovered core sample K-904.</p></article>" +
			"</body></html>"

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write([]byte(htmlDoc))
		}))
		defer srv.Close()

		out := runCLI(t,
			"-lib", libDir,
			"-model", modelPath,
			"-src", srv.URL+"/report.html",
			"-q", "Who calibrated the deep ice radar at Aurora Station?",
			"-stride", "128",
			"-topk", "3",
		)
		if !strings.Contains(out, "Elena Alvarez") {
			t.Fatalf("expected multi-window HTTP HTML answer containing 'Elena Alvarez', got:\n%s", out)
		}
		if strings.Contains(out, "1 window(s)") {
			t.Fatalf("expected multi-window execution (>1 window), got:\n%s", out)
		}
	})
}
