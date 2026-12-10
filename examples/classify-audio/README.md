# classify-audio

Decodes a RIFF/WAVE recording, binds a `pkg/pipeline` audio classifier (`pipeline.Audio` + `pipeline.AutoMel()` + `pipeline.Scores`), and prints top-K predicted classes.

## What this example shows

The program demonstrates audio decoding paired with metadata-driven `pkg/pipeline` inference:

- `audio.DecodeWAVBytes` supporting PCM 8/16/24/32-bit and IEEE `float32` WAV files
- `pipeline.Audio(pipeline.SampleRate(*rate), pipeline.AutoMel())` to downmix multi-channel audio to mono, resample to `-rate` Hz, automatically extract 64-bin (YAMNet) or 80-bin (Whisper) log-mel spectrograms when required by the model shape, and zero-pad or truncate cleanly into the input tensor buffer
- `pipeline.Scores(pipeline.TopK(*topK), pipeline.ScoreSoftmax, pipeline.LabelsFile(*labelsPath))` to rank predictions and resolve external or embedded model labels

## Prerequisites

Install Go `1.27` or newer and supply an audio classification `.tflite` model (such as YAMNet) alongside a RIFF/WAVE `.wav` recording.

## Flags

Specify `-model` and `-wav`, and optionally customize labels, result count, or target sample rate:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Path to an audio classification `.tflite` model. |
| `-wav` | `""` (required) | Path to a RIFF/WAVE `.wav` audio file. |
| `-labels` | `""` | Optional newline-separated class label file; falls back to embedded model labels when present. |
| `-topk` | `5` | Number of top-scoring predictions to display. |
| `-rate` | `16000` | Target sample rate in Hz (`pipeline.SampleRate`). |
| `-lib` | `""` | Directory containing `libLiteRt`; falls back to `LITERT_LIB` or `libfetch.Fetch(ctx, libfetch.LatestVersion)`. |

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

`AutoMel()` automatically enables `audio.DefaultYAMNetConfig()` when the input tensor has rank `>= 2` and ends in dimension `64`, `audio.DefaultWhisperConfig()` when ending in `80`, or passes the resampled mono waveform through otherwise.
