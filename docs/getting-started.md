# Getting Started with litert-go

`litert-go` runs `.tflite` machine learning models directly inside Go processes using Google's LiteRT `2.4.1+` shared libraries without CGO. You can provision the native runtime automatically in code or point the loader to an explicit directory on disk.

!!! tip "Prefer a task-focused walkthrough?"

    Follow the [Tutorials](tutorials.md) to build image classifiers, object detectors, audio taggers, or embedding pipelines, or browse all 12 CLI programs in the [Examples Gallery](examples.md).

---

## 1. Prerequisites

1. Install **Go `1.26.2` or newer**.
2. Add the module to your Go project:

```bash
go get github.com/vladimirvivien/litert-go@latest
```

`litert-go` requires no C compiler (`CGO_ENABLED=0` works out of the box) and adds only `github.com/ebitengine/purego` and `github.com/jupiterrider/ffi` to your `go.mod`.

---

## 2. Method 1: Automatic Runtime Fetching

Pass `litert.WithAutoFetch()` to `litert.Open` or `litert.OpenBytes` when your application starts. On the first run, `pkg/libfetch` downloads the official LiteRT `2.4.1` binaries for your OS and architecture into your user cache directory, verifies their MD5 and SHA-256 hashes, and loads them in-process.

### Example Program ([`examples/quickstart/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/main.go))

```go
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/vladimirvivien/litert-go/pkg/litert"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "quickstart: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	modelPath := flag.String("model", "testdata/simple_l2_norm.tflite", "path to float32 .tflite model")
	libDir := flag.String("lib", "", "directory containing libLiteRt shared library")
	flag.Parse()

	opts := []litert.OpenOption{
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if *libDir != "" {
		opts = append(opts, litert.WithLibDir(*libDir))
	} else {
		opts = append(opts, litert.WithAutoFetch())
	}

	ctx := context.Background()
	eng, err := litert.Open(ctx, *modelPath, opts...)
	if err != nil {
		return err
	}
	defer func() { _ = eng.Close() }()

	if abi, abiErr := litert.RuntimeABIVersion(); abiErr == nil {
		fmt.Println("LiteRT ABI:", abi)
	}

	sig := eng.DefaultSignature()
	inSpec := sig.Inputs()[0]
	outSpec := sig.Outputs()[0]

	n, ok := inSpec.Type.NumElements()
	if !ok || n == 0 {
		return fmt.Errorf("expected statically sized input tensor, got %v", inSpec.Type.Shape)
	}
	inData := make([]float32, n)
	for i := range inData {
		inData[i] = 2.0
	}

	outputs, err := eng.Run(ctx, litert.NamedInputs{inSpec.Name: inData})
	if err != nil {
		return err
	}

	res, ok := outputs[outSpec.Name].([]float32)
	if !ok || len(res) == 0 {
		return fmt.Errorf("unexpected output %q type %T", outSpec.Name, outputs[outSpec.Name])
	}
	fmt.Printf("Output %q len=%d first=%.6f\n", outSpec.Name, len(res), res[0])
	return nil
}
```

Run the program directly from a clone of `litert-go` (or pass `-model path/to/model.tflite`):

```bash
go run ./examples/quickstart
```

*(Host-specific ABI details and timings differ.)*

```text
LiteRT ABI: 1.7.0
Output "tfl.l2_normalization" len=768 first=0.036084
```

---

## 3. Method 2: Explicit Library Directory

For air-gapped hosts, containers, or CI jobs, prefetch the shared libraries once using `examples/libfetch` and set `LITERT_LIB` or pass `litert.WithLibDir(dir)`.

=== "Linux / macOS"

    ```bash
    go run github.com/vladimirvivien/litert-go/examples/libfetch@latest -dir "$HOME/.cache/litert-2.4.1" -version 2.4.1
    LITERT_LIB="$HOME/.cache/litert-2.4.1" go run main.go
    ```

=== "Windows PowerShell"

    ```powershell
    go run github.com/vladimirvivien/litert-go/examples/libfetch@latest -dir "$Env:USERPROFILE\.cache\litert-2.4.1" -version 2.4.1
    $Env:LITERT_LIB = "$Env:USERPROFILE\.cache\litert-2.4.1"
    go run main.go
    ```

In code, call `litert.WithLibDir(dir)` to override `LITERT_LIB`:

```go
eng, err := litert.Open(ctx, "model.tflite",
	litert.WithLibDir("/opt/litert/2.4.1"),
	litert.WithAccelerator(litert.AccelCPU),
)
```

---

## 4. Supported Desktop Platforms

`pkg/libfetch` resolves the prebuilt LiteRT `2.4.1` bucket automatically for these desktop targets:

| `GOOS/GOARCH` | Bucket Platform | Shared Library | Notes |
|---|---|---|---|
| `linux/amd64` | `linux_x86_64` | `libLiteRt.so` | CPU XNNPACK and GPU delegates |
| `linux/arm64` | `linux_arm64` | `libLiteRt.so` | Edge ARM64 Linux targets |
| `darwin/arm64` | `macos_arm64` | `libLiteRt.dylib` | Apple Silicon macOS |
| `windows/amd64` | `windows_x86_64` | `libLiteRt.dll` | Also fetches `dxcompiler.dll` and `dxil.dll` for WebGPU/D3D12 |
| `windows/arm64` | `windows_arm64` | `libLiteRt.dll` | Windows on ARM64 |

---

## 5. Inspect a Model Before Writing Inference Code

Use `examples/inspect` to print a `.tflite` file's signatures, tensor names, element types, shapes, quantization scales, and embedded metadata keys before you write preprocessing logic:

```bash
go run ./examples/inspect -model testdata/simple_l2_norm.tflite
```

*(Host-specific ABI details and paths differ.)*

```text
LiteRT ABI: 1.7.0
Model: testdata/simple_l2_norm.tflite

Signature [0] "<placeholder signature>":
  input[0] "arg0" dtype=f32 shape=[1 768]
  output[0] "tfl.l2_normalization" dtype=f32 shape=[1 768]
```

---

## Next Steps

* **Hands-on projects** → [Tutorials Overview](tutorials.md)
* **High-level APIs and zero-alloc loops** → [Engine & Runner Guide](engine-and-runner.md)
* **Image, video, audio, and tensor helpers** → [Vision, Audio & Tensor Guide](vision-audio-tensor.md)
* **Hardware delegation and caches** → [Accelerators & Performance Guide](accelerators-and-performance.md)
* **All 12 sample programs** → [Examples Gallery](examples.md)
* **Common setup fixes** → [Troubleshooting](troubleshooting.md)
