# Extractive Question Answering Walkthrough

Build a Go CLI program ([main.go](./main.go), [wordpiece.go](./wordpiece.go), and [source.go](./source.go)) that reads a local text or HTML file or fetches a remote HTTP/HTTPS document, runs **MobileBERT QA** through a reusable `litert.Runner`, and extracts verbatim answer spans for natural-language questions.

```text
+-----------------------+    plain text     +---------------------+
| -src (file or URL)    | ----------------> | WordPiece Tokenizer |
| HTML strip & collapse |                   | 384-token windows   |
+-----------------------+                   +----------+----------+
                                                       | input_ids, input_mask, segment_ids
                                                       v
+-----------------------+  start/end logits +---------------------+
| Span Decoder & Ranker | <---------------- | LiteRT Runner       |
| verbatim substrings   |                   | MobileBERT QA model |
+-----------------------+                   +---------------------+
```

Unlike generative language models that sample new text token by token, an extractive QA model points directly to the start and end positions of an answer already present in the source passage. Three focused parts divide the work cleanly:

- **`litert-go` (`pkg/libfetch`, `pkg/litert`):** Stages `libLiteRt` via `libfetch.Fetch(ctx, libfetch.LatestVersion)` (or `-lib` / `LITERT_LIB`), opens the model locally with `litert.Open`, extracts `vocab.txt` when packed inside `.tflite` metadata, and pins `input_ids`, `input_mask`, `segment_ids`, `start_logits`, and `end_logits` buffers inside one `litert.Runner` reused across document windows.
- **[wordpiece.go](./wordpiece.go):** Implements uncased WordPiece tokenization (`##` subword continuations, Latin accent folding, punctuation and CJK splitting) using the Go standard library while preserving exact UTF-8 byte offsets back into the original document so extracted answers keep their original casing and formatting.
- **[source.go](./source.go):** Loads documents from disk or over HTTP/HTTPS (`net/http`), strips `<script>`, `<style>`, comments, and HTML markup (`html.UnescapeString`), and normalizes whitespace before tokenization.

## About the model

This walkthrough uses Google's **MobileBERT QA** model (`mobilebert_float_20191023.tflite` paired with `vocab.txt`, Apache License 2.0), trained on SQuAD v1.1 for low-latency extractive question answering.

Inspecting the model reports three `int32` input tensors of length `384` and two `float32` logit output tensors:

- **Input `input_ids` (`i32[1, 384]`):** WordPiece vocabulary IDs formatted as `[CLS] question [SEP] passage [SEP]`, right-padded with `[PAD]` (`0`).
- **Input `input_mask` (`i32[1, 384]`):** Attention mask set to `1` for real query and passage tokens and `0` for trailing padding slots.
- **Input `segment_ids` (`i32[1, 384]`):** Token type IDs set to `0` for `[CLS] question [SEP]` and `1` for `passage [SEP]`, distinguishing the question from the document.
- **Output `end_logits` (`f32[1, 384]`, index `0`):** Unnormalized log-odds score for each token position being the inclusive end of the answer span.
- **Output `start_logits` (`f32[1, 384]`, index `1`):** Unnormalized log-odds score for each token position being the start of the answer span.

Notice that MobileBERT QA exports `end_logits` at `output[0]` and `start_logits` at `output[1]`, reversing alphabetical order. Four parts of the code handle this model layout explicitly:

1. **Named tensor binding:** `bindQABuffers` resolves `input_ids`, `input_mask`, `segment_ids`, `start_logits`, and `end_logits` by tensor name (`resolveTensor`) rather than hardcoding positional indices, preventing swapped start/end scores and supporting models whose serving signatures reorder outputs.
2. **Sibling or embedded vocabulary lookup:** `mobilebert_float_20191023.tflite` ships with a separate `vocab.txt` (30,522 entries) rather than embedded `TFLITE_METADATA`. `loadModelVocab` checks `-vocab`, then embedded `TFLITE_METADATA` (`eng.ParsedMetadata()` / `eng.AssociatedFile`), and finally falls back to a sibling `vocab.txt` in the same directory as `-model`.
3. **Sliding-window chunking:** Because each invocation accepts at most 384 tokens, `buildFeatures` caps the query (`64` tokens max) and slides overlapping passage windows (`-stride`, default `128` tokens) across long documents or web pages while reusing one `litert.Runner`.
4. **Passage-only span decoding:** `collectWindowCandidates` evaluates `(start, end)` pairs strictly within `[docTokenStart, docTokenEnd)` (`start <= end`, length `<= -max-answer`) and maps `[docByteStart[s]:docByteEnd[e]]` back to the source string so answers are exact verbatim substrings from the passage.

## Run the example

You need Go `1.27` or newer plus `curl` and `unzip`. Run all commands below from the repository root (if your working directory is `examples/bert-qa/`, replace `go run ./examples/bert-qa` with `go run .`).

Download and unpack the MobileBERT QA model and `vocab.txt` into a temporary directory outside the repository:

```sh
mkdir -p /tmp/litert-qa
curl -fsSL -o /tmp/litert-qa/mobilebert_qa_vocab.zip \
  https://storage.googleapis.com/download.tensorflow.org/models/tflite/bert_qa/mobilebert_qa_vocab.zip
unzip -o /tmp/litert-qa/mobilebert_qa_vocab.zip -d /tmp/litert-qa
```

Verify the model's signature and tensor order with [inspect](../inspect/README.md):

```sh
go run ./examples/inspect -model /tmp/litert-qa/mobilebert_float_20191023.tflite
```

On the first run without `-lib` or `LITERT_LIB`, `libfetch.Fetch(ctx, libfetch.LatestVersion)` downloads and caches the LiteRT shared libraries automatically before printing the signature:

```text
LiteRT ABI: 1.7.0
Model: /tmp/litert-qa/mobilebert_float_20191023.tflite

Signature [0] <placeholder signature>(input_ids: i32[1, 384], input_mask: i32[1, 384], segment_ids: i32[1, 384]) -> (end_logits: f32[1, 384], start_logits: f32[1, 384]):
  input[0] "input_ids" dtype=i32 shape=[1, 384]
  input[1] "input_mask" dtype=i32 shape=[1, 384]
  input[2] "segment_ids" dtype=i32 shape=[1, 384]
  output[0] "end_logits" dtype=f32 shape=[1, 384]
  output[1] "start_logits" dtype=f32 shape=[1, 384]
```

Five fictional sample documents covering different domains ship under [samples/](./samples) for immediate testing:

| Sample file | Topic | Try asking |
| :--- | :--- | :--- |
| [samples/tech.txt](./samples/tech.txt) | Distributed database release | `Who is the chief architect of VortexDB 4.2?` |
| [samples/finance.txt](./samples/finance.txt) | Corporate earnings and M&A | `What was Meridian Rail Holdings fourth-quarter revenue?` |
| [samples/world_affairs.txt](./samples/world_affairs.txt) | Maritime treaty summit | `Where will the Joint Harbor Monitoring Authority operate?` |
| [samples/science.txt](./samples/science.txt) | Deep-sea trench expedition | `What depth did Nautilus-7 reach in the Kermadec Trench?` |
| [samples/history_culture.txt](./samples/history_culture.txt) | Conservatory restoration | `Who originally designed the Solstice Civic Conservatory?` |

Because `vocab.txt` sits next to `mobilebert_float_20191023.tflite` in `/tmp/litert-qa`, you can omit `-vocab` (or pass `-vocab /tmp/litert-qa/vocab.txt` explicitly):

```sh
go run ./examples/bert-qa \
  -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src examples/bert-qa/samples/tech.txt \
  -q "Who is the chief architect of VortexDB 4.2?"
```

The top-ranked answer spans print to `stdout` (timing varies by host CPU):

```text
Source:   examples/bert-qa/samples/tech.txt (1012 chars, 205 tokens, 1 window(s))
Question: Who is the chief architect of VortexDB 4.2?
Elapsed:  259ms

Top answers:
  1. Nadia Okafor (score: 12.593)
  2. Nadia Okafor, (score: 5.565)
  3. chief architect Nadia Okafor (score: 5.157)
```

Try the remaining local sample documents to verify numeric, date, and organization extraction across domains:

```sh
go run ./examples/bert-qa -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src examples/bert-qa/samples/finance.txt \
  -q "What was Meridian Rail Holdings fourth-quarter revenue?"

go run ./examples/bert-qa -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src examples/bert-qa/samples/world_affairs.txt \
  -q "Who was appointed as the first chair of the secretariat?"

go run ./examples/bert-qa -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src examples/bert-qa/samples/science.txt \
  -q "What was the temperature of the fluid discharged by the basalt vents?"

go run ./examples/bert-qa -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src examples/bert-qa/samples/history_culture.txt \
  -q "How many botanical glass plates did curators preserve?"
```

Observed top-1 output from each sample file:

```text
finance.txt:         1. $3.84 billion (score: 14.151)
world_affairs.txt:   1. Envoy Amara Diallo (score: 15.571)
science.txt:         1. 312 degrees Celsius (score: 23.078)
history_culture.txt: 1. 1,450 (score: 13.593)
```

Pass an `http://` or `https://` URL to `-src` to query remote plain-text or HTML documents across sliding windows:

```sh
go run ./examples/bert-qa \
  -model /tmp/litert-qa/mobilebert_float_20191023.tflite \
  -src https://raw.githubusercontent.com/vladimirvivien/litert-go/main/README.md \
  -q "What Go version does litert-go require?"
```

When a document exceeds a single 384-token window, `bert-qa` scans overlapping chunks automatically and ranks candidate answer spans across all windows.

Pass `-gpu` to enable `litert.AccelGPU` alongside `litert.AccelCPU` fallback on supported devices.

### CLI flags

Pass flags after `go run ./examples/bert-qa` to customize vocabulary resolution, sliding-window stride, answer ranking, acceleration, or runtime paths:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to a BERT or MobileBERT QA `.tflite` model. |
| `-vocab` | `""` | Path to WordPiece `vocab.txt`; falls back to embedded model metadata or sibling `vocab.txt`. |
| `-src` | `""` (required) | Local file path or `http://` / `https://` URL of the document to query. |
| `-q` | `""` (required) | Question to answer from `-src`. |
| `-topk` | `3` | Maximum number of ranked answer spans to print. |
| `-max-answer` | `30` | Maximum answer length in WordPiece tokens. |
| `-stride` | `128` | Sliding-window stride in WordPiece tokens for documents longer than one window. |
| `-threads` | `4` | CPU XNNPACK thread count. |
| `-gpu` | `false` | Enable `litert.AccelGPU` alongside `litert.AccelCPU` fallback. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

## Code walkthrough

The implementation splits cleanly across three files: [source.go](./source.go) ingests local and HTTP text, [wordpiece.go](./wordpiece.go) tokenizes queries and passages into fixed windows and decodes answer spans, and [main.go](./main.go) binds tensors and drives the `litert.Runner` loop.

### Step 1 — Load local files or remote HTTP/HTTPS documents

`loadSource` in [source.go](./source.go) inspects the `-src` scheme and dispatches to either `loadHTTP` (30-second timeout and 5 MiB body limit) or `loadLocalFile`:

```go
func loadSource(ctx context.Context, src string) (string, error) {
	src = strings.TrimSpace(src)
	if src == "" {
		return "", fmt.Errorf("empty document source")
	}

	var (
		text string
		err  error
	)
	if isHTTPURL(src) {
		text, err = loadHTTP(ctx, &http.Client{Timeout: httpTimeout}, src)
	} else {
		text, err = loadLocalFile(src)
	}
	if err != nil {
		return "", err
	}
	if text == "" {
		return "", fmt.Errorf("source %q produced no readable text", src)
	}
	return text, nil
}
```

When either an `.html`/`.htm` extension, an HTML `Content-Type` header, or leading `<!doctype html` / `<html>` tags indicates HTML input, `extractTextFromHTML` removes `<!-- ... -->` comments, skips `<script>`, `<style>`, `<noscript>`, and `<svg>` blocks, strips markup tags while preserving word boundaries, decodes HTML entities (`html.UnescapeString`), and collapses whitespace into single spaces.

### Step 2 — Tokenize text with byte offsets and pack sliding windows

`parseVocab` loads the line-delimited `vocab.txt` map and locates `[PAD]`, `[UNK]`, `[CLS]`, and `[SEP]`. Next, `tokenize` in [wordpiece.go](./wordpiece.go) splits input text along whitespace, BERT punctuation, and CJK boundaries, records exact UTF-8 `[origStart, origEnd)` byte offsets, normalizes lowercase and Latin accents (`foldLatinRune`, `unicode.Mn`), and applies greedy longest-match `##` WordPiece segmentation:

```go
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
```

`buildFeatures` then packs `[CLS] query [SEP] docSlice [SEP]` into `[384]` tensors (`inputIDs`, `inputMask`, and `segmentIDs`), stepping across long documents by `-stride` tokens and filling `docByteStart` / `docByteEnd` exclusively inside the passage region `[docTokenStart, docTokenEnd)`.

### Step 3 — Open LiteRT and bind tensors by name

`openEngine` resolves `-lib`, `LITERT_LIB`, or `libfetch.Fetch(ctx, libfetch.LatestVersion)`, then opens and compiles the `.tflite` model with `litert.WithLibDir(dir)`, `litert.AccelCPU` (plus `litert.AccelGPU` when `-gpu` is set), and XNNPACK threads. `loadModelVocab` checks `-vocab`, embedded `TFLITE_METADATA` associated files (`meta.AssociatedFileByType("VOCABULARY")`), and a sibling `vocab.txt` next to `-model`.

Because MobileBERT QA emits `end_logits` at `output[0]` and `start_logits` at `output[1]`, `bindQABuffers` uses `resolveTensor` to match each signature tensor by exact name first (falling back to substring matching) and verifies element dtypes (`i32` inputs, `f32` outputs) and buffer byte lengths:

```go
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
```

Outputs resolve the same way with `"start_logits"` (`"start"`) and `"end_logits"` (`"end"`), guaranteeing `bufs.startLogits` and `bufs.endLogits` stay distinct and properly oriented regardless of model export order.

### Step 4 — Run sliding-window inference and extract verbatim answers

`answerDocument` demonstrates the lower-level multi-tensor `litert.Runner` API directly: it allocates `startLogits` and `endLogits` output slices once outside the loop, copies each feature window's `int32` slices into the runner via `TensorBuffer.WriteSlice`, invokes `runner.Run(ctx)`, and reads logits back via `TensorBuffer.ReadSliceInto`:

```go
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
```

`collectWindowCandidates` picks the top-scoring `start` and `end` token positions within `[feat.docTokenStart, feat.docTokenEnd)` so `[CLS]`, question tokens, and `[PAD]` slots never appear as answers. Each candidate span scores `startLogits[s] + endLogits[e]`, slices verbatim text from `docText[bStart:bEnd]`, and deduplicates overlapping window hits in `rankAnswers`.

## Verification and related examples

Run the unit tests covering WordPiece tokenization, sliding-window packing, span decoding, local/HTTP HTML ingestion, and the five included sample files with race detection enabled:

```sh
go test -race -v ./examples/bert-qa/...
```

For related text, embedding, and model inspection examples, see:

- [inspect](../inspect/README.md) — print model signatures, input/output tensor names, quantization metadata, and embedded files
- [embed](../embed/README.md) — compute normalized embeddings and cosine similarity across runs
- [embed-search](../embed-search/README.md) — rank document vectors with `pkg/pipeline` over a reusable `litert.Runner`
- [quickstart](../quickstart/README.md) — fetch the runtime with `libfetch.Fetch`, open a local fixture model, and run one-shot inference
