# Getting Started with litert-go

`litert-go` brings Google's [LiteRT](https://ai.google.dev/edge/litert) `2.4.1+` ([GitHub](https://github.com/google-ai-edge/LiteRT))—Google's on-device runtime for high-performance ML deployment on edge and desktop platforms—directly into Go programs. You can provision the native runtime automatically in code or point the loader to a pre-staged directory on disk.

!!! tip "Looking for image, video, or audio walkthroughs?"

    Start with the [Pipeline Guide](pipeline.md) or follow the step-by-step [Tutorials](tutorials.md) for computer vision, object detection, audio tagging, and embeddings. The quickstart below walks through installation, runtime provisioning, and running your first `.tflite` model with `pkg/pipeline` (or direct `Engine.Run`).

---

## 1. Prerequisites

1. Install **Go `1.27` or newer**.
2. Add the module to your Go project:

```bash
go get github.com/vladimirvivien/litert-go@latest
```

Build portable binaries with standard `go build` (`CGO_ENABLED=0`); `litert-go` loads Google's prebuilt LiteRT shared library dynamically in-process at runtime.

---

## 2. Method 1: Automatic Runtime Fetching

Pass `litert.WithAutoFetch()` to `litert.Open` or `litert.OpenBytes` when your application starts. On the first run, `pkg/libfetch` downloads the official LiteRT `2.4.1` binaries for your OS and architecture into your user cache directory, verifies their MD5 and SHA-256 hashes, and loads them in-process.

### Example Programs

=== "High-Level Pipeline (Recommended)"

    Bind `pipeline.New` directly onto `*litert.Engine` so `litert-go` inspects tensor shapes and element types automatically and runs `embed.Run(ctx, inData)` against the included `testdata/simple_l2_norm.tflite` fixture:

    ```go
    package main

    import (
    	"context"
    	"fmt"
    	"log"

    	"github.com/vladimirvivien/litert-go/pkg/litert"
    	"github.com/vladimirvivien/litert-go/pkg/pipeline"
    )

    func main() {
    	ctx := context.Background()
    	eng, err := litert.Open(ctx, "testdata/simple_l2_norm.tflite",
    		litert.WithAutoFetch(),
    		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
    		litert.WithLogSeverity(litert.LogWarning),
    	)
    	if err != nil {
    		log.Fatal(err)
    	}
    	defer func() { _ = eng.Close() }()

    	embed, err := pipeline.New(eng,
    		pipeline.Vector[float32](),
    		pipeline.Embedding(pipeline.L2Normalize()),
    	)
    	if err != nil {
    		log.Fatal(err)
    	}

    	inData := make([]float32, 768)
    	for i := range inData {
    		inData[i] = 2.0
    	}

    	out, err := embed.Run(ctx, inData)
    	if err != nil {
    		log.Fatal(err)
    	}
    	fmt.Printf("Output len=%d first=%.6f\n", len(out), out[0])
    }
    ```

    Run the repository's ready-to-run `pkg/pipeline` embedding demo ([`examples/embed-search/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/embed-search/main.go)) directly from a clone of `litert-go`:

    ```bash
    go run ./examples/embed-search
    ```

    *(Host-specific runtime logs and timings differ.)*

    ```text
    CosineSimilarity(baseline, similar   ) = 0.998758
    CosineSimilarity(baseline, orthogonal) = 0.004908
    ```

=== "Direct Engine.Run (examples/quickstart)"

    For one-shot multi-tensor calls or direct signature control, see [`examples/quickstart/main.go`](https://github.com/vladimirvivien/litert-go/blob/main/examples/quickstart/main.go):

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

    	outputs, err := eng.Run(ctx, litert.Inputs{inSpec.Name: inData})
    	if err != nil {
    		return err
    	}

    	res, err := outputs.FirstSlice[float32]()
    	if err != nil {
    		return err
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

## 4. Supported Desktop & Edge Platforms

`pkg/libfetch` resolves the prebuilt LiteRT `2.4.1` runtime automatically for these desktop and edge targets:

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

Signature [0] <placeholder signature>(arg0: f32[1, 768]) -> (tfl.l2_normalization: f32[1, 768]):
  input[0] "arg0" dtype=f32 shape=[1, 768]
  output[0] "tfl.l2_normalization" dtype=f32 shape=[1, 768]
```

---

## Next Steps

* **Hands-on projects** → [Tutorials Overview](tutorials.md)
* **High-level inference pipelines** → [Pipeline Guide](pipeline.md)
* **Direct Engine, Runner, pools & zero-copy buffers** → [Engine & Runner Guide](engine-and-runner.md)
* **Image, video, audio, and tensor helpers** → [Vision, Audio & Tensor Guide](vision-audio-tensor.md)
* **Hardware delegation and caches** → [Accelerators & Performance Guide](accelerators-and-performance.md)
* **Runnable sample programs** → [Examples Gallery](examples.md)
* **Common setup fixes** → [Troubleshooting](troubleshooting.md)
