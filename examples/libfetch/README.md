# libfetch

Downloads checksum-verified LiteRT prebuilt shared libraries from Google Cloud Storage or a custom HTTP(S) URL and prints the staged directory path.

## What this example shows

The command wraps `pkg/libfetch` for standalone setup scripts and CI caching:

- `libfetch.Fetch(ctx, versionOrURL, ...)` with an explicit release version (`libfetch.LatestVersion`, `"2.5.0"`) or custom HTTP(S) archive/library URL
- Default core runtime + GPU accelerator staging (`libfetch.WithGPUSupport`), with optional opt-in vendor NPU plugins (`libfetch.WithVendor`)
- `libfetch.WithDir`, `libfetch.WithPlatform`, `libfetch.WithSHA256`, and `libfetch.WithLogf`
- Deterministic offline cache fallback when GCS is unreachable and the requested tiers and vendors are already cached
- Stdout path emission so callers can capture the staged directory in shell variables

## Prerequisites

Install Go `1.27` or newer and ensure network access to Google's LiteRT release storage (or your custom HTTP(S) mirror), plus Microsoft's DirectX Shader Compiler release when targeting `windows_x86_64`.

## Flags

Pass flags to choose a GCS release version or custom HTTP(S) URL, output directory, checksum, or target platform:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-version` | `latest` | LiteRT GCS release version (`latest`, `2.5.0`, etc.). |
| `-url` | `""` | Custom HTTP(S) archive (`.zip`, `.tar.gz`, `.tgz`) or shared library URL (overrides `-version`). |
| `-sha256` | `""` | Optional expected 64-character hex SHA-256 digest for `-url` downloads. |
| `-dir` | `""` | Destination directory; defaults to the OS user cache directory (`litert-go/lib/<version>/<platform>`). |
| `-platform` | `""` | Target bucket platform override (for example `linux_x86_64`, `linux_arm64`, `macos_arm64`, `windows_x86_64`, `windows_arm64`). |
| `-gpu` | `true` | Include GPU accelerator libraries (and DirectX Shader Compiler DLLs on `windows_x86_64`). Set `-gpu=false` for core runtime only. |
| `-vendor` | `""` | Optional NPU vendor plugin bundle; repeatable or comma-separated (`apple_coreai`, `intel_openvino`, `qualcomm`, `nvidia`, `mediatek`, `google_tensor`, `all`). Cannot be combined with `-url`. |
| `-q` | `false` | Suppress progress logs on `stderr` so only the destination path prints on `stdout`. |

## Run

By default, GCS release downloads stage the core runtime and GPU accelerators while skipping optional vendor NPU plugins. Stage the latest release, pin a version such as `2.5.0`, limit to core CPU only, opt into vendor NPU plugins, or pull from a custom archive URL:

```sh
go run ./examples/libfetch -version latest
go run ./examples/libfetch -dir .cache/litert-2.5.0 -version 2.5.0
go run ./examples/libfetch -dir .cache/litert-2.5.0-cpu -version 2.5.0 -gpu=false
go run ./examples/libfetch -dir .cache/litert-2.5.0 -version 2.5.0 -vendor intel_openvino
go run ./examples/libfetch -dir .cache/litert-2.5.0 -version 2.5.0 -vendor nvidia,qualcomm
go run ./examples/libfetch -url https://example.com/litert-linux-x64.tar.gz -sha256 <hex>
```

## Example output

With `-q` into the default cache directory, stdout prints the resolved library directory (host-specific paths differ):

```text
/home/alice/.cache/litert-go/lib/latest/linux_x86_64
```

## Notes

Progress messages always write to `stderr` while the final staged directory prints to `stdout`, enabling direct assignment in shells:

```sh
LITERT_LIB="$(go run ./examples/libfetch -q)"
```
