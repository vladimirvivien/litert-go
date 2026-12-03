# Process Audio & Extract Log-Mel Spectrograms

Decode RIFF/WAVE audio, normalize sample rates to mono 16 kHz PCM, and extract STFT log-mel spectrograms in pure Go using `pkg/audio` before running `.tflite` audio classification or speech models. The full runnable program lives in [`examples/classify-audio/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go).

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~8 min</span>
  <span class="lrt-pill lrt-pill--emerald">Audio DSP</span>
  <span class="lrt-pill lrt-pill--amber">WAV + Log-Mel</span>
  <span class="lrt-pill lrt-pill--violet">YAMNet / Whisper</span>
</div>

---

## Step 1 — Decode WAV Audio and Normalize to 16 kHz Mono

`audio.DecodeWAVBytes` (and streaming `audio.DecodeWAV`) parses RIFF/WAVE headers across 8-bit, 16-bit, 24-bit, and 32-bit integer PCM as well as 32-bit IEEE float waveforms, including `WAVE_FORMAT_EXTENSIBLE`. Pass the decoded `audio.PCM` value to `audio.PreparePCM` to downmix multi-channel recordings to mono and linearly resample to 16 kHz:

```go
rawWAV, err := os.ReadFile("sound.wav")
if err != nil {
	log.Fatalf("read wav: %v", err)
}

pcm, err := audio.DecodeWAVBytes(rawWAV)
if err != nil {
	log.Fatalf("decode wav: %v", err)
}

mono16k := audio.PreparePCM(pcm, 16000)
fmt.Printf("Source: %d Hz, %d ch -> Resampled mono: %d samples\n",
	pcm.SampleRate, pcm.Channels, len(mono16k))
```

---

## Step 2 — Extract Log-Mel Spectrograms (When Required)

Some `.tflite` audio models accept raw 16 kHz waveforms (such as the standard YAMNet TF Hub release), while others expect precomputed `[numFrames, numMelBins]` log-mel spectrograms (such as Whisper encoders or spectrogram-input classifiers).

Create an `audio.MelExtractor` once and reuse it across recordings or worker goroutines. `NewMelExtractor` precomputes the Hann window and triangular mel filterbank up front, and `Extract` is safe for concurrent calls:

```go
// Use DefaultYAMNetConfig() (64 mels) or DefaultWhisperConfig() (80 mels).
ext, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
if err != nil {
	log.Fatalf("mel extractor: %v", err)
}

features, numFrames := ext.Extract(mono16k)
fmt.Printf("Extracted %d frames x %d mel bins (%d values)\n",
	numFrames, ext.Config().NumMelBins, len(features))
```

Customize `audio.MelConfig` for any sample rate, window length, hop step, power-of-2 FFT size, or mel frequency bounds:

```go
customExt, err := audio.NewMelExtractor(audio.MelConfig{
	SampleRate:     16000,
	FrameLength:    400, // 25 ms at 16 kHz
	HopLength:      160, // 10 ms hop
	FFTLength:      512, // power of 2 >= FrameLength
	NumMelBins:     80,
	MelLowHz:       0.0,
	MelHighHz:      8000.0,
	LogFloor:       1e-10,
	PeriodicWindow: true,
})
```

---

## Step 3 — Match Model Input Shape and Run on CPU

Inspect `eng.DefaultSignature().Inputs()[0]` to decide whether the loaded `.tflite` model expects raw waveform samples or 64-bin spectrogram frames, pad or slice to `inSpec.Type.NumElements()` when statically shaped, and run inference with `litert.AccelCPU`:

!!! note "CPU execution for waveform FFT models"

    Audio models that embed `RFFT2D` or `COMPLEX64` operations inside the `.tflite` graph (such as waveform YAMNet) should run with `litert.WithAccelerator(litert.AccelCPU)`. Compute spectrograms in Go with `pkg/audio` or execute those graphs on CPU XNNPACK.

```go
eng, err := litert.Open(ctx, modelPath,
	litert.WithAutoFetch(),
	litert.WithAccelerator(litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithLogSeverity(litert.LogWarning),
)
if err != nil {
	log.Fatalf("open: %v", err)
}
defer func() { _ = eng.Close() }()

sig := eng.DefaultSignature()
inSpec := sig.Inputs()[0]
outSpec := sig.Outputs()[0]

var input []float32
if len(inSpec.Type.Shape) >= 2 && inSpec.Type.Shape[len(inSpec.Type.Shape)-1] == 64 {
	input, _ = ext.Extract(mono16k)
} else {
	input = mono16k
}

if want, ok := inSpec.Type.NumElements(); ok && len(input) != want {
	padded := make([]float32, want)
	copy(padded, input)
	input = padded
}

outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: input})
if err != nil {
	log.Fatalf("run: %v", err)
}

rawScores, err := litert.OutputSlice[float32](outputs, outSpec.Name)
if err != nil {
	log.Fatalf("output: %v", err)
}
scores := tensor.Softmax(rawScores)
for _, cls := range vision.ClassifyTopK(scores, labels, 5) {
	fmt.Printf("[%d] %-28s %.4f\n", cls.Index, cls.Label, cls.Score)
}
```

---

## Run the Repository Example

Run [`examples/classify-audio`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go) against any `.wav` recording and `.tflite` audio classifier:

```bash
go run ./examples/classify-audio -model path/to/yamnet.tflite -wav path/to/sound.wav -labels path/to/yamnet_class_map.txt -topk 5
```

## Next Steps

* Build vector embeddings and cosine similarity search in [Generate Embeddings & Similarity Search](tutorial-embeddings.md).
* Review every `pkg/audio` and `pkg/tensor` helper in [Vision, Audio & Tensor](vision-audio-tensor.md).
