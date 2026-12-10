# Process Audio & Extract Log-Mel Spectrograms

Decode RIFF/WAVE recordings with `pkg/audio` and execute `.tflite` audio classification or speech models directly via `pkg/pipeline` (`pipeline.Audio` + `pipeline.AutoMel()` + `pipeline.Scores`), with optional custom `MelConfig` tuning or direct `pkg/audio` DSP helpers. The full runnable program lives in [`examples/classify-audio/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go).

<div class="lrt-meta-bar">
  <span class="lrt-pill lrt-pill--cyan">~8 min</span>
  <span class="lrt-pill lrt-pill--emerald">Audio DSP</span>
  <span class="lrt-pill lrt-pill--amber">WAV + Log-Mel</span>
  <span class="lrt-pill lrt-pill--violet">YAMNet / Whisper</span>
</div>

---

## Step 1 — Decode WAV Audio

`audio.DecodeWAVBytes` (and streaming `audio.DecodeWAV`) parses RIFF/WAVE headers across 8-bit, 16-bit, 24-bit, and 32-bit integer PCM as well as 32-bit IEEE float waveforms, including `WAVE_FORMAT_EXTENSIBLE`:

```go
rawWAV, err := os.ReadFile("sound.wav")
if err != nil {
	log.Fatalf("read wav: %v", err)
}

pcm, err := audio.DecodeWAVBytes(rawWAV)
if err != nil {
	log.Fatalf("decode wav: %v", err)
}
fmt.Printf("Decoded WAV: %d Hz, %d ch, %d samples\n",
	pcm.SampleRate, pcm.Channels, len(pcm.Samples))
```

---

## Step 2 — Classify Audio with `pkg/pipeline`

`pipeline.Audio(pipeline.SampleRate(16000), pipeline.AutoMel())` mixes multi-channel recordings to mono, resamples to 16 kHz, automatically extracts 64-mel YAMNet or 80-mel Whisper log-mel spectrograms when the input tensor ends in `64` or `80` (or passes the resampled waveform through directly otherwise), and zero-pads or truncates cleanly into mapped native memory.

!!! note "CPU execution for waveform FFT models"

    Audio models that embed `RFFT2D` or `COMPLEX64` operations inside the `.tflite` graph (such as waveform YAMNet) should run with `litert.WithAccelerator(litert.AccelCPU)`. Compute spectrograms in Go with `pkg/audio` / `AutoMel()` or execute those graphs on CPU XNNPACK.

```go
libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
if err != nil {
	log.Fatalf("fetch lib: %v", err)
}

eng, err := litert.Open(ctx, modelPath,
	litert.WithLibDir(libDir),
	litert.WithAccelerator(litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithLogSeverity(litert.LogWarning),
)
if err != nil {
	log.Fatalf("open: %v", err)
}
defer func() { _ = eng.Close() }()

classify, err := pipeline.New(eng,
	pipeline.Audio(pipeline.SampleRate(16000), pipeline.AutoMel()),
	pipeline.Scores(pipeline.TopK(5), pipeline.ScoreSoftmax, pipeline.LabelsFile(labelsPath)),
)
if err != nil {
	log.Fatalf("pipeline: %v", err)
}

results, err := classify.Run(ctx, pcm)
if err != nil {
	log.Fatalf("run: %v", err)
}
for _, cls := range results {
	fmt.Printf("[%d] %-28s %.4f\n", cls.Index, cls.Label, cls.Score)
}
```

---

## Step 3 — Custom Spectrograms & Direct `pkg/audio` DSP

Pass an explicit `audio.MelConfig` into `pipeline.Audio` whenever your model expects non-default FFT dimensions, hop steps, or mel bounds—or switch to `pipeline.AudioSamples(...)` when feeding pre-decoded `[]float32` audio samples directly instead of WAV `audio.PCM`:

```go
customPipe, err := pipeline.New(eng,
	pipeline.Audio(pipeline.MelConfig(audio.MelConfig{
		SampleRate:     16000,
		FrameLength:    400, // 25 ms at 16 kHz
		HopLength:      160, // 10 ms hop
		FFTLength:      512, // power of 2 >= FrameLength
		NumMelBins:     80,
		MelLowHz:       0.0,
		MelHighHz:      8000.0,
		LogFloor:       1e-10,
		PeriodicWindow: true,
	})),
	pipeline.Scores(pipeline.TopK(5), pipeline.ScoreSoftmax),
)
```

For lower-level `Runner` loops or standalone spectrogram extraction without `pkg/pipeline`, combine `audio.PreparePCM` with a reusable concurrent-safe `audio.MelExtractor` (precomputing the Hann window and triangular mel filterbank once at startup):

```go
mono16k := audio.PreparePCM(pcm, 16000)

// Use DefaultYAMNetConfig() (64 mels) or DefaultWhisperConfig() (80 mels).
ext, err := audio.NewMelExtractor(audio.DefaultYAMNetConfig())
if err != nil {
	log.Fatalf("mel extractor: %v", err)
}

features, numFrames := ext.Extract(mono16k)
fmt.Printf("Extracted %d frames x %d mel bins (%d values)\n",
	numFrames, ext.Config().NumMelBins, len(features))
```

---

## Run the Repository Example

Run [`examples/classify-audio`](https://github.com/vladimirvivien/litert-go/blob/main/examples/classify-audio/main.go) against any `.wav` recording and `.tflite` audio classifier:

```bash
go run ./examples/classify-audio -model path/to/yamnet.tflite -wav path/to/sound.wav -labels path/to/yamnet_class_map.txt -topk 5
```

## Next Steps

* Build vector embeddings and cosine similarity search in [Generate Embeddings & Similarity Search](tutorial-embeddings.md).
* Explore every audio option (`SampleRate`, `MelConfig`, `AutoMel`, `AudioSamples`) in the [Pipeline Guide](pipeline.md).
* Review every `pkg/audio` and `pkg/tensor` helper in [Vision, Audio & Tensor](vision-audio-tensor.md).
