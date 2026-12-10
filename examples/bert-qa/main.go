// Command bert-qa performs extractive question answering over local text/HTML
// files or remote HTTP/HTTPS documents using a TFLite MobileBERT or BERT QA
// model and Go standard-library WordPiece tokenization.
package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
)

type config struct {
	modelPath string
	vocabPath string
	src       string
	question  string
	topK      int
	maxAnswer int
	stride    int
	threads   int
	useGPU    bool
	libDir    string
}

type qaBuffers struct {
	inputIDs    *litert.TensorBuffer
	inputMask   *litert.TensorBuffer
	segmentIDs  *litert.TensorBuffer
	startLogits *litert.TensorBuffer
	endLogits   *litert.TensorBuffer
	seqLen      int
}

// main executes the bert-qa CLI and exits non-zero on error.
func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "bert-qa: %v\n", err)
		os.Exit(1)
	}
}

// run parses CLI flags, loads the document source and WordPiece vocabulary,
// compiles the QA model into a reusable Runner, evaluates sliding token
// windows across the document, and prints the top-K ranked answer spans.
func run() error {
	var cfg config
	flag.StringVar(&cfg.modelPath, "model", "", "path to BERT or MobileBERT QA .tflite model")
	flag.StringVar(&cfg.vocabPath, "vocab", "", "optional path to WordPiece vocab.txt (defaults to embedded or sibling vocab.txt)")
	flag.StringVar(&cfg.src, "src", "", "local file path or http:// / https:// URL of the document")
	flag.StringVar(&cfg.question, "q", "", "question to answer from the document")
	flag.IntVar(&cfg.topK, "topk", 3, "maximum number of ranked answers to print")
	flag.IntVar(&cfg.maxAnswer, "max-answer", 30, "maximum answer length in WordPiece tokens")
	flag.IntVar(&cfg.stride, "stride", 128, "sliding-window stride in WordPiece tokens")
	flag.IntVar(&cfg.threads, "threads", 4, "CPU thread count")
	flag.BoolVar(&cfg.useGPU, "gpu", false, "enable GPU accelerator with CPU fallback")
	flag.StringVar(&cfg.libDir, "lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	if cfg.modelPath == "" || cfg.src == "" || strings.TrimSpace(cfg.question) == "" {
		return fmt.Errorf("usage: bert-qa -model mobilebert_qa.tflite [-vocab vocab.txt] -src doc_or_url -q \"your question\"")
	}
	if cfg.topK <= 0 || cfg.maxAnswer <= 0 || cfg.stride <= 0 {
		return fmt.Errorf("-topk, -max-answer, and -stride must all be positive")
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	docText, err := loadSource(ctx, cfg.src)
	if err != nil {
		return err
	}

	eng, err := openEngine(ctx, cfg)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	v, err := loadModelVocab(eng, cfg.modelPath, cfg.vocabPath)
	if err != nil {
		return err
	}

	runner, err := eng.NewRunner()
	if err != nil {
		return err
	}
	defer func() { _ = runner.Close() }()

	bufs, err := bindQABuffers(eng.DefaultSignature(), runner)
	if err != nil {
		return err
	}

	queryTokens := tokenize(v, cfg.question)
	if len(queryTokens) == 0 {
		return fmt.Errorf("question %q produced no WordPiece tokens", cfg.question)
	}
	docTokens := tokenize(v, docText)
	if len(docTokens) == 0 {
		return fmt.Errorf("source %q produced no WordPiece tokens", cfg.src)
	}

	features, err := buildFeatures(v, queryTokens, docTokens, bufs.seqLen, defaultMaxQueryTokens, cfg.stride)
	if err != nil {
		return err
	}

	start := time.Now()
	answers, err := answerDocument(ctx, runner, bufs, features, docText, cfg.maxAnswer, cfg.topK)
	if err != nil {
		return err
	}
	elapsed := time.Since(start)

	fmt.Printf("Source:   %s (%d chars, %d tokens, %d window(s))\n",
		cfg.src, len(docText), len(docTokens), len(features))
	fmt.Printf("Question: %s\n", strings.TrimSpace(cfg.question))
	fmt.Printf("Elapsed:  %v\n\n", elapsed.Round(time.Millisecond))
	if len(answers) == 0 {
		fmt.Println("No answer spans extracted.")
		return nil
	}
	fmt.Println("Top answers:")
	for i, ans := range answers {
		fmt.Printf("  %d. %s (score: %.3f)\n", i+1, ans.Text, ans.Score)
	}
	return nil
}

// openEngine resolves or fetches the LiteRT runtime via libfetch.Fetch and
// compiles cfg.modelPath with CPU XNNPACK threads, optional GPU delegation with
// CPU fallback, and warning-level logging.
func openEngine(ctx context.Context, cfg config) (*litert.Engine, error) {
	dir := cfg.libDir
	if dir == "" {
		dir = os.Getenv(loader.EnvVar)
	}
	if dir == "" {
		var fetchErr error
		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
		if fetchErr != nil {
			return nil, fetchErr
		}
	}

	accel := litert.AccelCPU
	if cfg.useGPU {
		accel |= litert.AccelGPU
	}
	return litert.Open(ctx, cfg.modelPath,
		litert.WithLibDir(dir),
		litert.WithAccelerator(accel),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: cfg.threads}),
		litert.WithLogSeverity(litert.LogWarning),
	)
}

// loadModelVocab resolves the WordPiece vocabulary in priority order: an
// explicit -vocab file, embedded model metadata or ZIP trailer assets, or a
// sibling vocab.txt beside modelPath.
func loadModelVocab(eng *litert.Engine, modelPath, vocabPath string) (*vocab, error) {
	if vocabPath != "" {
		return loadVocabFile(vocabPath)
	}
	if eng != nil {
		if raw := findEmbeddedVocab(eng); len(raw) > 0 {
			return parseVocab(bytes.NewReader(raw))
		}
	}
	sibling := filepath.Join(filepath.Dir(modelPath), "vocab.txt")
	if v, err := loadVocabFile(sibling); err == nil {
		return v, nil
	}
	return nil, fmt.Errorf("could not locate vocab.txt next to %q or inside model metadata; pass -vocab path/to/vocab.txt", modelPath)
}

// loadVocabFile opens and parses a newline-delimited WordPiece vocabulary file.
func loadVocabFile(path string) (*vocab, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open vocabulary %q: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	return parseVocab(f)
}

// findEmbeddedVocab searches TFLITE_METADATA associated files (by VOCABULARY
// type or vocab.txt filename) and the model ZIP trailer for embedded
// vocabulary bytes.
func findEmbeddedVocab(eng *litert.Engine) []byte {
	if meta, err := eng.ParsedMetadata(); err == nil {
		if af, ok := meta.AssociatedFileByType("VOCABULARY"); ok {
			if len(af.Data) > 0 {
				return af.Data
			}
			if raw, fErr := eng.AssociatedFile(af.Name); fErr == nil && len(raw) > 0 {
				return raw
			}
		}
		for _, in := range meta.Inputs {
			for _, af := range in.AssociatedFiles {
				if !strings.EqualFold(filepath.Base(af.Name), "vocab.txt") {
					continue
				}
				if len(af.Data) > 0 {
					return af.Data
				}
				if raw, fErr := eng.AssociatedFile(af.Name); fErr == nil && len(raw) > 0 {
					return raw
				}
			}
		}
	}
	if raw, err := eng.AssociatedFile("vocab.txt"); err == nil && len(raw) > 0 {
		return raw
	}
	return nil
}

// bindQABuffers resolves and validates the three int32 QA input buffers
// (input_ids, input_mask, segment_ids) and two float32 logit output buffers
// (start_logits, end_logits) on runner, returning them with the shared seqLen.
func bindQABuffers(sig *litert.Signature, runner *litert.Runner) (*qaBuffers, error) {
	if sig == nil {
		return nil, fmt.Errorf("model has no default signature")
	}
	inSpecs := sig.Inputs()
	if len(inSpecs) < 3 {
		return nil, fmt.Errorf("expected >= 3 QA input tensors, got %d", len(inSpecs))
	}
	outSpecs := sig.Outputs()
	if len(outSpecs) < 2 {
		return nil, fmt.Errorf("expected >= 2 QA output tensors, got %d", len(outSpecs))
	}

	inMaskSpec, inMaskBuf, err := resolveTensor(inSpecs, runner.Input, "input_mask", []string{"mask"})
	if err != nil {
		return nil, fmt.Errorf("input mask: %w", err)
	}
	inSegSpec, inSegBuf, err := resolveTensor(inSpecs, runner.Input, "segment_ids", []string{"segment", "token_type", "type"})
	if err != nil {
		return nil, fmt.Errorf("segment ids: %w", err)
	}
	inIDSpec, inIDBuf, err := resolveTensor(inSpecs, runner.Input, "input_ids", []string{"ids", "input_word_ids"})
	if err != nil {
		return nil, fmt.Errorf("input ids: %w", err)
	}
	if inIDBuf == inMaskBuf || inIDBuf == inSegBuf || inMaskBuf == inSegBuf {
		return nil, fmt.Errorf("ambiguous QA input tensor names; expected distinct input_ids, input_mask, and segment_ids")
	}

	seqLen := -1
	for _, spec := range []litert.TensorSpec{inIDSpec, inMaskSpec, inSegSpec} {
		if spec.Type.ElementType != litert.ElementInt32 {
			return nil, fmt.Errorf("input %q has dtype %s, expected i32", spec.Name, spec.Type.ElementType)
		}
		if len(spec.Type.Shape) == 0 {
			return nil, fmt.Errorf("input %q has empty shape", spec.Name)
		}
		dim := int(spec.Type.Shape[len(spec.Type.Shape)-1])
		if dim <= 0 {
			return nil, fmt.Errorf("input %q has invalid sequence length %d", spec.Name, dim)
		}
		if seqLen < 0 {
			seqLen = dim
		} else if seqLen != dim {
			return nil, fmt.Errorf("mismatched input sequence lengths: %d vs %d", seqLen, dim)
		}
	}

	outStartSpec, outStartBuf, err := resolveTensor(outSpecs, runner.Output, "start_logits", []string{"start"})
	if err != nil {
		return nil, fmt.Errorf("start logits: %w", err)
	}
	outEndSpec, outEndBuf, err := resolveTensor(outSpecs, runner.Output, "end_logits", []string{"end"})
	if err != nil {
		return nil, fmt.Errorf("end logits: %w", err)
	}
	if outStartBuf == outEndBuf {
		return nil, fmt.Errorf("ambiguous QA output tensor names; expected distinct start_logits and end_logits")
	}

	wantOutBytes := uint64(seqLen) * 4
	for _, item := range []struct {
		spec litert.TensorSpec
		buf  *litert.TensorBuffer
	}{
		{spec: outStartSpec, buf: outStartBuf},
		{spec: outEndSpec, buf: outEndBuf},
	} {
		if item.spec.Type.ElementType != litert.ElementFloat32 {
			return nil, fmt.Errorf("output %q has dtype %s, expected f32", item.spec.Name, item.spec.Type.ElementType)
		}
		sz, pErr := item.buf.PackedSize()
		if pErr != nil {
			return nil, fmt.Errorf("output %q packed size: %w", item.spec.Name, pErr)
		}
		if sz < wantOutBytes {
			return nil, fmt.Errorf("output %q byte size %d smaller than expected %d", item.spec.Name, sz, wantOutBytes)
		}
	}

	return &qaBuffers{
		inputIDs:    inIDBuf,
		inputMask:   inMaskBuf,
		segmentIDs:  inSegBuf,
		startLogits: outStartBuf,
		endLogits:   outEndBuf,
		seqLen:      seqLen,
	}, nil
}

// resolveTensor locates a tensor in specs by exact name first, falling back to
// case-insensitive substring matching, and returns both its spec and bound
// Runner TensorBuffer.
func resolveTensor(
	specs []litert.TensorSpec,
	getBuf func(int) *litert.TensorBuffer,
	exact string,
	substrings []string,
) (litert.TensorSpec, *litert.TensorBuffer, error) {
	for i, sp := range specs {
		if sp.Name == exact {
			buf := getBuf(i)
			if buf == nil {
				return litert.TensorSpec{}, nil, errors.New("missing bound runner buffer")
			}
			return sp, buf, nil
		}
	}
	for i, sp := range specs {
		lower := strings.ToLower(sp.Name)
		for _, sub := range substrings {
			if strings.Contains(lower, sub) {
				buf := getBuf(i)
				if buf == nil {
					return litert.TensorSpec{}, nil, errors.New("missing bound runner buffer")
				}
				return sp, buf, nil
			}
		}
	}
	return litert.TensorSpec{}, nil, fmt.Errorf("tensor %q not found in model signature", exact)
}

// answerDocument runs each sliding-window qaFeature through the reusable
// runner, extracts candidate answer spans from start and end logits, and
// returns the deduplicated top-K answers ranked across all windows.
func answerDocument(
	ctx context.Context,
	runner *litert.Runner,
	bufs *qaBuffers,
	features []qaFeature,
	docText string,
	maxAnswerLen int,
	topK int,
) ([]answer, error) {
	startLogits := make([]float32, bufs.seqLen)
	endLogits := make([]float32, bufs.seqLen)

	var candidates []answer
	for winIdx, feat := range features {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		if err := bufs.inputIDs.WriteSlice(feat.inputIDs); err != nil {
			return nil, fmt.Errorf("write input_ids (window %d): %w", winIdx, err)
		}
		if err := bufs.inputMask.WriteSlice(feat.inputMask); err != nil {
			return nil, fmt.Errorf("write input_mask (window %d): %w", winIdx, err)
		}
		if err := bufs.segmentIDs.WriteSlice(feat.segmentIDs); err != nil {
			return nil, fmt.Errorf("write segment_ids (window %d): %w", winIdx, err)
		}
		if err := runner.Run(ctx); err != nil {
			return nil, fmt.Errorf("run inference (window %d): %w", winIdx, err)
		}
		if err := bufs.startLogits.ReadSliceInto(startLogits); err != nil {
			return nil, fmt.Errorf("read start_logits (window %d): %w", winIdx, err)
		}
		if err := bufs.endLogits.ReadSliceInto(endLogits); err != nil {
			return nil, fmt.Errorf("read end_logits (window %d): %w", winIdx, err)
		}
		candidates = append(candidates,
			collectWindowCandidates(feat, docText, startLogits, endLogits, winIdx, maxAnswerLen, defaultNBestSize)...)
	}

	return rankAnswers(candidates, topK), nil
}
