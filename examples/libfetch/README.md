# libfetch

Downloads checksum-verified LiteRT prebuilt shared libraries for the host or a specified target platform and prints the staged directory path.

## What this example shows

The command wraps the `pkg/libfetch` downloader for standalone setup scripts and CI caching:

- `libfetch.Fetch` with `WithVersion`, `WithDir`, `WithPlatform`, and `WithLogf`
- `libfetch.DefaultVersion` (`2.4.1`) as the default prebuilt release target
- Stdout path emission so callers can capture the staged directory in shell variables

## Prerequisites

Install Go `1.26.2` or newer and ensure network access to Google's LiteRT release storage (plus Microsoft's DirectX Shader Compiler release when targeting `windows_x86_64`).

## Flags

Pass flags to override the release version, output path, or target platform:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-version` | `2.4.1` | LiteRT prebuilt release version (`libfetch.DefaultVersion`). |
| `-dir` | `""` | Destination directory; defaults to the OS user cache directory (`litert-go/lib/<version>/<platform>`). |
| `-platform` | `""` | Target bucket platform override (for example `linux_x86_64`, `linux_arm64`, `macos_arm64`, `windows_x86_64`, `windows_arm64`). |
| `-q` | `false` | Suppress progress logs on `stderr` so only the destination path prints on `stdout`. |

## Run

Stage LiteRT `2.4.1` into `.cache/litert-2.4.1`, or capture the default user-cache directory into `LITERT_LIB`:

```sh
go run ./examples/libfetch -dir .cache/litert-2.4.1 -version 2.4.1
```

## Example output

With `-q` into the default cache directory, stdout prints the resolved library directory (host-specific paths differ):

```text
/home/alice/.cache/litert-go/lib/2.4.1/linux_x86_64
```

## Notes

Progress messages always write to `stderr` while the final staged directory prints to `stdout`, enabling direct assignment in shells:

```sh
LITERT_LIB="$(go run ./examples/libfetch -q)"
```
