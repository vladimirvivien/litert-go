# Getting Started with litert-go

`litert-go` brings Google's [LiteRT](https://ai.google.dev/edge/litert) `2.5.0+` ([GitHub](https://github.com/google-ai-edge/LiteRT))—Google's on-device runtime for high-performance ML deployment on edge and desktop platforms—directly into Go programs. `litert.Open` loads local `.tflite` files and runtime libraries strictly offline; stage runtime libraries programmatically with `pkg/libfetch` and `.tflite` models with `pkg/modelfetch`, or point to pre-staged paths on disk.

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

### Toolchain & Runtime Compatibility Policy

* **Go toolchain**: `go.mod` pins a minor-only directive (`go 1.27`) so CI and downstream builds automatically pick up the latest Go patch release for security fixes, tracking the latest two supported Go minor releases as newer minors ship.
* **LiteRT runtime**: Targets LiteRT `2.5.0+` (`2.x`). CI verifies pinned `2.5.0` prebuilts on every change and checks compatibility weekly against LiteRT `latest`.
* **Dependencies & security**: Root `go.mod` restricts direct dependencies strictly to `github.com/ebitengine/purego` and `github.com/jupiterrider/ffi`, verified in CI alongside `govulncheck` scanning and scheduled fuzz runs.

---

## 2. Method 1: Programmatic Runtime & Model Staging (`libfetch` & `modelfetch`)

Stage the LiteRT runtime explicitly with `libfetch.Fetch(ctx, target, opts...)`—passing `libfetch.LatestVersion` (`"latest"`), a pinned release such as `"2.5.0"`, or a custom HTTP(S) archive/library URL—and stage remote `.tflite` models with `modelfetch.Fetch(ctx, ref, opts...)` using a Hugging Face path (`owner/repo/model.tflite`) or any HTTP(S) URL. GCS fetches stage the core runtime and GPU accelerators by default; pass `libfetch.WithGPUSupport(false)` for the core runtime only or repeatable `libfetch.WithVendor(...)` options to add vendor NPU plugins. Both cache downloads locally and fall back deterministically to the local cache when offline, failing fast if the requested artifact is not cached.

### Example Programs

=== "High-Level Pipeline (Recommended)"

    Stage the LiteRT runtime with `libfetch.Fetch`, open the local `testdata/simple_l2_norm.tflite` fixture, and bind `pipeline.New` onto `*litert.Engine`:

    ```go
    package main

    import (
    	"context"
    	"fmt"
    	"log"

    	"github.com/vladimirvivien/litert-go/pkg/libfetch"
    	"github.com/vladimirvivien/litert-go/pkg/litert"
    	"github.com/vladimirvivien/litert-go/pkg/pipeline"
    )

    func main() {
    	ctx := context.Background()
    	libDir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
    	if err != nil {
    		log.Fatal(err)
    	}

    	eng, err := litert.Open(ctx, "testdata/simple_l2_norm.tflite",
    		litert.WithLibDir(libDir),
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

    	"github.com/vladimirvivien/litert-go/pkg/libfetch"
    	"github.com/vladimirvivien/litert-go/pkg/litert"
    	"github.com/vladimirvivien/litert-go/pkg/loader"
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

    	ctx := context.Background()
    	dir := *libDir
    	if dir == "" {
    		dir = os.Getenv(loader.EnvVar)
    	}
    	if dir == "" {
    		var fetchErr error
    		dir, fetchErr = libfetch.Fetch(ctx, libfetch.LatestVersion)
    		if fetchErr != nil {
    			return fetchErr
    		}
    	}

    	eng, err := litert.Open(ctx, *modelPath,
    		litert.WithLibDir(dir),
    		litert.WithAccelerator(litert.AccelCPU),
    		litert.WithCPUOptions(litert.CPUOptions{NumThreads: 2}),
    		litert.WithLogSeverity(litert.LogWarning),
    	)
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

## 3. Method 2: Pre-Staged Runtime & Models on Disk

For air-gapped hosts, containers, or CI jobs, prefetch the shared libraries once using `examples/libfetch` and download `.tflite` models with `examples/modelfetch` (or `curl`), then set `LITERT_LIB` or pass `litert.WithLibDir(dir)`.

=== "Linux / macOS"

    ```bash
    go run github.com/vladimirvivien/litert-go/examples/libfetch@latest -dir "$HOME/.cache/litert-latest" -version latest
    MODEL=$(go run github.com/vladimirvivien/litert-go/examples/modelfetch@latest -q -model owner/repo/model.tflite)
    LITERT_LIB="$HOME/.cache/litert-latest" go run main.go -model "$MODEL"
    ```

=== "Windows PowerShell"

    ```powershell
    go run github.com/vladimirvivien/litert-go/examples/libfetch@latest -dir "$Env:USERPROFILE\.cache\litert-latest" -version latest
    $Model = go run github.com/vladimirvivien/litert-go/examples/modelfetch@latest -q -model owner/repo/model.tflite
    $Env:LITERT_LIB = "$Env:USERPROFILE\.cache\litert-latest"
    go run main.go -model $Model
    ```

In code, call `litert.WithLibDir(dir)` to override `LITERT_LIB`:

```go
eng, err := litert.Open(ctx, "model.tflite",
	litert.WithLibDir("/opt/litert/2.5.0"),
	litert.WithAccelerator(litert.AccelCPU),
)
```

---

## 4. Supported Desktop & Edge Platforms

`pkg/libfetch` resolves prebuilt LiteRT (`2.5.0+`) shared libraries automatically for these desktop and edge targets:

| `GOOS/GOARCH` | Bucket Platform | Shared Library | Notes |
|---|---|---|---|
| `linux/amd64` | `linux_x86_64` | `libLiteRt.so` | CPU XNNPACK and GPU delegates |
| `linux/arm64` | `linux_arm64` | `libLiteRt.so` | Edge ARM64 Linux targets |
| `darwin/arm64` | `macos_arm64` | `libLiteRt.dylib` | Apple Silicon macOS |
| `windows/amd64` | `windows_x86_64` | `libLiteRt.dll` | Also fetches `dxcompiler.dll` and `dxil.dll` for WebGPU/D3D12 |
| `windows/arm64` | `windows_arm64` | `libLiteRt.dll` | Windows on ARM64 |

By default, `libfetch.Fetch` stages core and GPU libraries only; vendor NPU plugins are opt-in via repeatable `WithVendor(...)` options (see [Accelerators & Performance](accelerators-and-performance.md)).

---

## 5. Inspect a Model Before Writing Inference Code

Use `examples/inspect` to print a `.tflite` file's signatures, tensor names, element types, shapes, quantization scales, and embedded metadata keys before you write preprocessing logic:

```bash
go run ./examples/inspect -model testdata/simple_l2_norm.tflite
```

*(Host-specific ABI details and paths differ.)*

```text
LiteRT ABI: 1.7.0
Accelerators: GPU WebGPU (GPU, v1.0.0), CpuAccelerator (CPU, v1.0.0)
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
* **Production deployment, pools & benchmarks** → [Production Cookbook](production-cookbook.md)
* **Runnable sample programs** → [Examples Gallery](examples.md)
* **Common setup fixes** → [Troubleshooting](troubleshooting.md)
