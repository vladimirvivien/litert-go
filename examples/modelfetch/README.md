# modelfetch

Downloads and caches `.tflite` models from Hugging Face (`owner/repo/.../model.tflite`) or any direct HTTP(S) URL and prints the local cached file path.

## What this example shows

The command wraps `pkg/modelfetch` for reproducible model staging in scripts, tutorials, and CI:

- `modelfetch.Fetch(ctx, modelRef, ...)` resolving Hugging Face references (`owner/repo/.../model.tflite` or `hf:owner/repo/.../model.tflite`) and direct `http://`/`https://` URLs
- Collision-free default caching under `LITERT_MODELS_DIR` or `<UserCacheDir>/litert-go/models`
- `modelfetch.WithDir`, `modelfetch.WithFilename`, `modelfetch.WithSHA256`, `modelfetch.WithAuthToken`, and `modelfetch.WithProgress`
- Resumable HTTP `Range` downloads with atomic rename and instant offline cache hits

## Prerequisites

Install Go `1.27` or newer and ensure network access to Hugging Face or your model URL (set `HF_TOKEN` or pass `-token` for gated Hugging Face repositories).

## Flags

Pass `-model` and optional cache, filename, checksum, or auth flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-model` | `""` (required) | Hugging Face ref (`owner/repo/model.tflite`) or direct HTTP(S) URL. |
| `-dir` | `""` | Explicit destination directory; omits default cache namespacing when set. |
| `-filename` | `""` | Optional destination filename override. |
| `-sha256` | `""` | Optional expected 64-character hex SHA-256 digest. |
| `-token` | `""` | Optional Bearer auth token (falls back to `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` on Hugging Face). |
| `-q` | `false` | Suppress progress output on `stderr` so only the cached path prints on `stdout`. |

## Run

Download and cache `EfficientDet-Lite0` from Google Storage or a Hugging Face `.tflite` path:

```sh
go run ./examples/modelfetch \
  -model https://storage.googleapis.com/download.tensorflow.org/models/tflite/task_library/object_detection/android/lite-model_efficientdet_lite0_detection_metadata_1.tflite

go run ./examples/modelfetch -model owner/repo/model.tflite
```

## Example output

With `-q`, `stdout` prints the cached local file path (host-specific paths differ):

```text
/home/alice/.cache/litert-go/models/url/storage.googleapis.com/a1b2c3d4e5f60718-lite-model_efficientdet_lite0_detection_metadata_1.tflite
```

## Notes

Progress output writes to `stderr` while the final local model path writes to `stdout`, enabling direct shell composition with inference examples:

```sh
MODEL="$(go run ./examples/modelfetch -q -model owner/repo/model.tflite)"
go run ./examples/inspect -model "$MODEL"
```
