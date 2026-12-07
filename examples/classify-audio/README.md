# classify-audio

Decodes a RIFF/WAVE recording, resamples audio to 16 kHz mono, extracts log-mel spectrogram features when required by the model, and prints top-K predicted classes.

## What this example shows

The program demonstrates end-to-end audio preprocessing and classification using `pkg/audio`, `pkg/litert`, `pkg/tensor`, and `pkg/vision`:

- `audio.DecodeWAVBytes` supporting PCM 8/16/24/32-bit and IEEE `float32` WAV files
- `audio.PreparePCM` to downmix multi-channel audio to mono and resample to `-rate` Hz
- `audio.NewMelExtractor(audio.DefaultYAMNetConfig())` to extract 64-bin log-mel spectrograms when the model input ends in dimension `64`
- `eng.Run` and `litert.OutputSlice[float32]`
- `tensor.Softmax` and `vision.ClassifyTopK` paired with external or embedded label lists

## Prerequisites

Install Go `1.26.2` or newer and supply an audio classification `.tflite` model (such as YAMNet) alongside a RIFF/WAVE `.wav` recording.

## Flags

Specify `-model` and `-wav`, and optionally customize labels, result count, or target sample rate:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to an audio classification `.tflite` model. |
| `-wav` | `""` (required) | Path to a RIFF/WAVE `.wav` audio file. |
| `-labels` | `""` | Optional newline-separated class label file; falls back to embedded model labels when present. |
| `-topk` | `5` | Number of top-scoring predictions to display. |
| `-rate` | `16000` | Target sample rate in Hz for `audio.PreparePCM`. |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `WithAutoFetch()`. |

## Run

Classify a `.wav` file using an audio model:

```sh
go run ./examples/classify-audio -model /path/to/yamnet.tflite -wav /path/to/sound.wav -labels /path/to/labels.txt
```

## Example output

Each top-K entry prints the class index, resolved label (or `class_<index>`), and probability score (scores and labels depend on your model and audio clip):

```text
[0] Speech                         0.7812
[494] Silence                      0.1045
[1] Child speech, kid speaking     0.0389
[2] Conversation                   0.0241
[42] Music                         0.0110
```

## Notes

When the first input tensor has rank `>= 2` and a trailing dimension of `64`, `classify-audio` runs `MelExtractor` with `DefaultYAMNetConfig()`; otherwise it passes the resampled mono waveform directly. If the input tensor specifies a static element count (`NumElements()`), features are zero-padded or truncated to match.
