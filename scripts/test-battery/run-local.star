#!/usr/bin/env kite
# run-local.star — Cross-platform Starkite local validation battery for litert-go.
#
# Runs hygiene, dependency checks, live runtime tests, GPU chaining, E2E,
# battery, 9-target fuzzing, govulncheck, and ARM64 cross-compilation on
# Windows, Linux/WSL2, or macOS.
#
# Example:
#   kite run ./scripts/test-battery/run-local.star \
#     --sandbox-enabled=false --env-inherit --timeout 1800 \
#     --var hygiene=true --var gpu_chain=true --var cross_compile=true
#
#   kite run ./scripts/test-battery/run-local.star \
#     --sandbox-enabled=false --env-inherit --timeout 2400 \
#     --var all=true

FUZZ_TARGETS = [
    ("./internal/capi", "^FuzzCAPILayoutAndCodecs$"),
    ("./pkg/litert", "^FuzzStringTensorCodec$"),
    ("./pkg/litert", "^FuzzOptionsTOML$"),
    ("./tests/battery", "^FuzzParseModelMetadata$"),
    ("./tests/battery", "^FuzzParseDetectorMetadata$"),
    ("./tests/battery", "^FuzzReadAssociatedFilesBytes$"),
    ("./tests/battery", "^FuzzDecodeWAVBytes$"),
    ("./tests/battery", "^FuzzVisionPreprocessAndPostprocess$"),
    ("./tests/battery", "^FuzzVisionRawVideoAdapters$"),
]

def _print_result(res):
    if res.stdout:
        print(res.stdout.rstrip("\n"))
    if res.stderr:
        print(res.stderr.rstrip("\n"))

def _default_lib_dir():
    plat = runtime.platform()
    if plat == "windows":
        local_app = os.env("LOCALAPPDATA", "")
        if local_app:
            cand = path(local_app) / "litert-go" / "lib" / "2.5.0" / "windows_x86_64"
            if cand.is_dir():
                return cand.string
    else:
        home_dir = os.home()
        if home_dir:
            arch = "arm64" if runtime.arch() == "arm64" else "x86_64"
            os_seg = "macos" if plat == "darwin" else "linux"
            cand = path(home_dir) / ".cache" / "litert-go" / "lib" / "2.5.0" / (os_seg + "_" + arch)
            if cand.is_dir():
                return cand.string
    return ""

def _depcheck(repo_root):
    go_mod = path(repo_root) / "go.mod"
    if not go_mod.is_file():
        print("ERROR: go.mod not found at", go_mod.string)
        return 1
    go_line = ""
    for line in go_mod.read_text().splitlines():
        trimmed = line.strip()
        if trimmed.startswith("go "):
            go_line = trimmed
            break
    parts = go_line.split()
    if len(parts) != 2:
        print("ERROR: invalid go directive in go.mod:", go_line)
        return 1
    ver_parts = parts[1].split(".")
    if len(ver_parts) != 2 or not ver_parts[0].isdigit() or not ver_parts[1].isdigit():
        print("ERROR: go directive must be minor-only (go X.Y), got:", go_line)
        return 1

    res = os.try_exec(
        "go",
        ["list", "-m", "-f", "{{if and (not .Main) (not .Indirect)}}{{.Path}}{{end}}", "all"],
        cwd=repo_root,
        timeout="60s",
    )
    if not res.ok:
        _print_result(res)
        return res.code if res.code != 0 else 1

    direct = sorted([ln.strip() for ln in res.stdout.splitlines() if ln.strip()])
    expected = ["github.com/ebitengine/purego", "github.com/jupiterrider/ffi"]
    if direct != expected:
        print("ERROR: unexpected direct deps:", direct, "expected:", expected)
        return 1
    print("depcheck: OK (" + go_line + ", deps=" + str(direct) + ")")
    return 0

def _run_step(cmd, args, cwd, env=None, timeout="300s", dry_run=False):
    if dry_run:
        print("  [dry-run]", cmd, " ".join(args))
        return 0
    res = os.try_exec(cmd, args, cwd=cwd, env=env, timeout=timeout)
    _print_result(res)
    return res.code

def main():
    repo_root = var_str("repo_root", cwd())
    lib_dir = var_str("lib_dir", os.env("LITERT_LIB", ""))
    if not lib_dir:
        lib_dir = _default_lib_dir()

    run_all = var_bool("all", False)
    do_hygiene = run_all or var_bool("hygiene", True)
    do_live = run_all or var_bool("live", False)
    do_gpu_chain = run_all or var_bool("gpu_chain", False)
    do_e2e = run_all or var_bool("e2e", False)
    do_battery = run_all or var_bool("battery", False)
    do_fuzz = run_all or var_bool("fuzz", False)
    do_vulncheck = run_all or var_bool("vulncheck", False)
    do_cross = run_all or var_bool("cross_compile", False)
    fuzz_time = var_str("fuzz_time", "5s")
    dry_run = var_bool("dry_run", False)

    need_lib = do_live or do_gpu_chain or do_e2e or do_battery
    if need_lib and not lib_dir and not dry_run:
        print("ERROR: set LITERT_LIB or pass --var lib_dir=<path> for live/GPU/E2E/battery phases.")
        os.exit(2)

    base_env = {}
    if lib_dir:
        base_env["LITERT_LIB"] = lib_dir

    results = []
    failed = False

    if do_hygiene:
        print("=== Phase: hygiene ===")
        rc = 0
        for args in [
            ["mod", "tidy"],
            ["fix", "./..."],
            ["fmt", "./..."],
            ["vet", "./..."],
            ["build", "./..."],
        ]:
            rc = _run_step("go", args, repo_root, dry_run=dry_run)
            if rc != 0:
                break
        if rc == 0 and not dry_run:
            rc = _depcheck(repo_root)
        if rc == 0 and os.which("golangci-lint"):
            rc = _run_step("golangci-lint", ["run", "./..."], repo_root, timeout="300s", dry_run=dry_run)
        results.append(("hygiene", rc))
        if rc != 0:
            failed = True

    if do_live:
        print("=== Phase: live integration (-tags integration,litertprofile -race -p 1) ===")
        rc = _run_step(
            "go",
            ["test", "-tags", "integration litertprofile", "-race", "-p", "1", "-count=1", "./..."],
            repo_root,
            env=base_env,
            timeout="900s",
            dry_run=dry_run,
        )
        results.append(("live", rc))
        if rc != 0:
            failed = True

    if do_gpu_chain:
        print("=== Phase: gpu_chain (examples/model-chain -gpu) ===")
        rc = _run_step(
            "go",
            ["run", "./examples/model-chain", "-gpu"],
            repo_root,
            env=base_env,
            timeout="180s",
            dry_run=dry_run,
        )
        results.append(("gpu_chain", rc))
        if rc != 0:
            failed = True

    if do_e2e:
        print("=== Phase: e2e (LITERT_E2E=1) ===")
        e2e_env = dict(base_env)
        e2e_env["LITERT_E2E"] = "1"
        rc = _run_step(
            "go",
            ["test", "-tags", "litertprofile", "-race", "-v", "-count=1", "./tests/e2e/..."],
            repo_root,
            env=e2e_env,
            timeout="900s",
            dry_run=dry_run,
        )
        results.append(("e2e", rc))
        if rc != 0:
            failed = True

    if do_battery:
        print("=== Phase: battery (LITERT_BATTERY=1) ===")
        bat_env = dict(base_env)
        bat_env["LITERT_BATTERY"] = "1"
        rc = _run_step(
            "go",
            ["test", "-tags", "litertprofile", "-race", "-v", "-count=1", "./tests/battery/..."],
            repo_root,
            env=bat_env,
            timeout="900s",
            dry_run=dry_run,
        )
        results.append(("battery", rc))
        if rc != 0:
            failed = True

    if do_fuzz:
        print("=== Phase: fuzz (9 targets, " + fuzz_time + " each) ===")
        rc = 0
        for pkg, pattern in FUZZ_TARGETS:
            rc = _run_step(
                "go",
                ["test", "-fuzz=" + pattern, "-fuzztime=" + fuzz_time, pkg],
                repo_root,
                env=base_env,
                timeout="300s",
                dry_run=dry_run,
            )
            if rc != 0:
                break
        results.append(("fuzz", rc))
        if rc != 0:
            failed = True

    if do_vulncheck:
        print("=== Phase: vulncheck ===")
        v_env = {"GOTOOLCHAIN": "go1.27.5"}
        rc = _run_step(
            "go",
            ["run", "golang.org/x/vuln/cmd/govulncheck@latest", "./..."],
            repo_root,
            env=v_env,
            timeout="300s",
            dry_run=dry_run,
        )
        results.append(("vulncheck", rc))
        if rc != 0:
            failed = True

    if do_cross:
        print("=== Phase: cross_compile (CGO_ENABLED=0 arm64) ===")
        rc = 0
        for target_os in ["linux", "darwin", "windows"]:
            c_env = {"CGO_ENABLED": "0", "GOOS": target_os, "GOARCH": "arm64"}
            rc = _run_step("go", ["build", "./pkg/..."], repo_root, env=c_env, timeout="180s", dry_run=dry_run)
            if rc != 0:
                break
        results.append(("cross_compile", rc))
        if rc != 0:
            failed = True

    summary = " ".join([name + "=" + str(code) for name, code in results])
    print("LOCAL_SUMMARY " + summary)
    if failed:
        os.exit(1)
