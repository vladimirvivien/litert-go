// Package litertgo is the module root for litert-go, Go bindings for Google's
// LiteRT CompiledModel runtime targeting general-purpose on-device .tflite
// inference.
//
// Core runtime, loader, and helper packages live under pkg/:
//
//   - pkg/pipeline: High-level, metadata-driven inference pipelines over Engine, Runner, and RunnerPool
//   - pkg/litert: Engine, Runner, RunnerPool, HostBuffer[T], Environment, Model, CompiledModel, TensorBuffer, Outputs, and embedded metadata/ZIP readers
//   - pkg/libfetch: Checksum-verified downloader for LiteRT prebuilt shared libraries (GCS releases or custom HTTP(S) URLs)
//   - pkg/modelfetch: Cached, resumable downloader for .tflite models from Hugging Face or direct HTTP(S) URLs
//   - pkg/loader: Dynamic shared-library discovery and OS DLL path setup
//   - pkg/tensor: Shape descriptors, Float16/BFloat16 scalars, Tensor[T], quantization, Softmax, TopK, L2Normalize, NMS
//   - pkg/vision: Image and raw video-frame preprocessing and postprocessing helpers
//   - pkg/audio: RIFF/WAVE decoding, resampling, and configurable log-mel spectrograms
//
// See README.md for usage examples and supported platforms.
package litertgo
