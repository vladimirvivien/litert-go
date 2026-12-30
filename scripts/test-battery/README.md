# litert-go Test Battery Scripts

Cross-platform validation scripts orchestrated with [Starkite](https://github.com/project-starkite/starkite) (`kite`) for running local batteries (Windows GPU / Linux / WSL2 / macOS) and ephemeral GCP Linux NVIDIA GPU validation runs.

## 1. Install Starkite (`kite`) Locally

### Windows (PowerShell)

```powershell
irm https://starkite.run/install.ps1 | iex
kite version
```

### Linux / macOS

```bash
curl -fsSL https://starkite.run/install.sh | PREFIX="$HOME/.local/bin" sh
kite version
```

### Direct Binary Download (Fallback)

Download the prebuilt binary for your platform from [GitHub Releases](https://github.com/project-starkite/starkite/releases) (`kite-linux-amd64`, `kite-darwin-arm64`, `kite-windows-amd64.exe`), place it on your `PATH`, and verify with `kite version`.

## 2. Local Validation (`run-local.star`)

`run-local.star` auto-detects `LITERT_LIB` (or default `litert-go` `2.5.0` cache paths) and runs selected phases across Windows, Linux/WSL2, or macOS:

```bash
# Default hygiene check (tidy, fix, fmt, vet, build, depcheck, golangci-lint)
kite run ./scripts/test-battery/run-local.star \
  --sandbox-enabled=false --env-inherit --timeout 600

# Hygiene + live GPU chaining + ARM64 cross-compile
kite run ./scripts/test-battery/run-local.star \
  --sandbox-enabled=false --env-inherit --timeout 600 \
  --var hygiene=true --var gpu_chain=true --var cross_compile=true

# Full local validation battery (all phases including 9 fuzz targets and govulncheck)
kite run ./scripts/test-battery/run-local.star \
  --sandbox-enabled=false --env-inherit --timeout 2400 \
  --var all=true
```

## 3. Ephemeral GCP Linux GPU Validation (`run-gcp-gpu.star`)

`run-gcp-gpu.star` archives the working tree, provisions an ephemeral Ubuntu 24.04 NVIDIA VM with `--boot-disk-auto-delete` (tries `SPOT` first, then `STANDARD` across 15 zones), downloads `kite-linux-amd64` on the VM, runs `gcp-gpu-setup.star` (Go, `golangci-lint`, NVIDIA 580 GL, LunarG Vulkan 1.4, reboot), verifies `SETUP_COMPLETE_REBOOTING`, runs `gcp-gpu-run.star` (full battery, fuzzing, `examples/model-chain -gpu`, CPU-vs-GPU benchmark), and unconditionally destroys all GCP resources (retried VM delete, orphaned boot disk check/delete, `instances list` and `disks list` verification, and temporary archive removal) before exiting.

### Preview Commands (Dry Run)

```bash
kite run ./scripts/test-battery/run-gcp-gpu.star \
  --sandbox-enabled=false --env-inherit \
  --var dry_run=true \
  --var project=my-gcp-project
```

### Default Run (`g2-standard-4` NVIDIA L4)

```bash
kite run ./scripts/test-battery/run-gcp-gpu.star \
  --sandbox-enabled=false --env-inherit --timeout 3600 \
  --var project=my-gcp-project
```

### T4 Override (`n1-standard-4` + 1x NVIDIA Tesla T4, Spot Only)

```bash
kite run ./scripts/test-battery/run-gcp-gpu.star \
  --sandbox-enabled=false --env-inherit --timeout 3600 \
  --var project=my-gcp-project \
  --var machine_type=n1-standard-4 \
  --var accelerator=type=nvidia-tesla-t4,count=1 \
  --var spot_only=true
```

### Key Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `project` | `$GOOGLE_CLOUD_PROJECT` | GCP project ID (required). |
| `vm_name` | `litert-go-test-gpu` | Ephemeral VM instance name. |
| `machine_type` | `g2-standard-4` | GCE machine type (bundled NVIDIA L4). |
| `accelerator` | `""` | Optional `--accelerator` flag (e.g., `type=nvidia-tesla-t4,count=1` for `n1-*`). |
| `disk_size_gb` | `80` | Boot disk size in GB. |
| `spot_only` | `false` | Fail if no `SPOT` capacity is available instead of falling back to `STANDARD`. |
| `standard_only` | `false` | Skip `SPOT` and provision `STANDARD` on-demand capacity directly. |
| `litert_version` | `2.5.0` | LiteRT runtime version staged via `examples/libfetch`. |
| `go_version` | `1.27.5` | Go toolchain version installed on the VM. |
| `run_fuzz` | `true` | Run all 9 fuzz targets (`make fuzz-battery`). |
| `run_bench` | `true` | Run CPU-vs-GPU `examples/benchmark` comparison. |
| `dry_run` | `false` | Print resolved commands without creating GCP resources. |
