#!/usr/bin/env kite
# gcp-gpu-run.star — Remote GPU validation battery runner for litert-go on GCP Linux.
#
# Stages LiteRT linux_x86_64 prebuilts (core + GPU) and runs hygiene, integration,
# E2E, extended battery (with LITERT_BATTERY_GPU=1), GPU chaining, CPU-vs-GPU
# benchmarks, and 9-target per-target fuzzing.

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

def _run_step(cmd, args, cwd, env=None, timeout="600s"):
    res = os.try_exec(cmd, args, cwd=cwd, env=env, timeout=timeout)
    _print_result(res)
    return res.code

def main():
    litert_version = var_str("litert_version", "2.5.0")
    run_fuzz = var_bool("run_fuzz", True)
    run_bench = var_bool("run_bench", True)
    bench_model_url = var_str(
        "bench_model_url",
        "https://storage.googleapis.com/mediapipe-models/image_embedder/mobilenet_v3_small/float32/latest/mobilenet_v3_small.tflite",
    )

    home_dir = os.home()
    work_dir = path(home_dir) / "litert-test"
    repo_dir = work_dir / "repo"
    lib_dir = work_dir / "lib"
    model_dir = work_dir / "models"
    mres = os.try_exec("mkdir", ["-p", lib_dir.string, model_dir.string], timeout="30s")
    if not mres.ok:
        _print_result(mres)
        print("ERROR: failed to create workspace directories")
        os.exit(2)

    path_env = "/usr/local/go/bin:" + home_dir + "/go/bin:" + os.env("PATH", "/usr/bin:/bin")
    os.setenv("PATH", path_env)
    go_bin = "/usr/local/go/bin/go" if path("/usr/local/go/bin/go").is_file() else "go"
    lint_bin = home_dir + "/go/bin/golangci-lint" if path(home_dir + "/go/bin/golangci-lint").is_file() else "golangci-lint"
    base_env = {
        "PATH": path_env,
        "LLVM_PROFILE_FILE": "/dev/null",
        "VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/nvidia_icd.json",
    }
    rt_env = dict(base_env)
    rt_env["LITERT_LIB"] = lib_dir.string

    print("=== GPU & Vulkan verification ===")
    nres = os.try_exec("nvidia-smi", [], env=base_env, timeout="60s")
    _print_result(nres)
    if not nres.ok:
        print("NVIDIA_SMI_FAILED")
        os.exit(2)

    vres = os.try_exec("vulkaninfo", ["--summary"], env=base_env, timeout="60s")
    _print_result(vres)
    if not vres.ok:
        print("VULKAN_SUMMARY_FAILED")
        os.exit(2)

    _print_result(os.try_exec("free", ["-h"], env=base_env, timeout="30s"))
    _print_result(os.try_exec("df", ["-h", home_dir], env=base_env, timeout="30s"))

    print("=== Staging LiteRT " + litert_version + " linux_x86_64 (core + GPU) ===")
    rc_fetch = _run_step(
        go_bin,
        ["run", "./examples/libfetch", "-dir", lib_dir.string, "-version", litert_version],
        cwd=repo_dir.string,
        env=base_env,
        timeout="600s",
    )
    if rc_fetch != 0:
        print("LIBFETCH_FAILED=" + str(rc_fetch))
        os.exit(3)
    _print_result(os.try_exec("ls", ["-lh", lib_dir.string], env=base_env, timeout="30s"))

    print("=== 1. Hygiene (depcheck, vet, build, golangci-lint) ===")
    rc_hygiene = 0
    for cmd, args in [
        ("make", ["depcheck"]),
        (go_bin, ["vet", "./..."]),
        (go_bin, ["build", "./..."]),
        (lint_bin, ["run", "./..."]),
    ]:
        rc_hygiene = _run_step(cmd, args, cwd=repo_dir.string, env=base_env, timeout="300s")
        if rc_hygiene != 0:
            break
    print("RC_HYGIENE=" + str(rc_hygiene))

    print("=== 2. Integration & unit tests (-tags integration,litertprofile -race -p 1) ===")
    rc_int = _run_step(
        go_bin,
        ["test", "-tags", "integration litertprofile", "-race", "-p", "1", "-count=1", "./..."],
        cwd=repo_dir.string,
        env=rt_env,
        timeout="900s",
    )
    print("RC_INT=" + str(rc_int))

    print("=== 3. End-to-end suite (LITERT_E2E=1) ===")
    e2e_env = dict(rt_env)
    e2e_env["LITERT_E2E"] = "1"
    rc_e2e = _run_step(
        go_bin,
        ["test", "-tags", "litertprofile", "-race", "-v", "-count=1", "./tests/e2e/..."],
        cwd=repo_dir.string,
        env=e2e_env,
        timeout="900s",
    )
    print("RC_E2E=" + str(rc_e2e))

    print("=== 4. Extended battery suite (LITERT_BATTERY=1, LITERT_BATTERY_GPU=1) ===")
    bat_env = dict(rt_env)
    bat_env["LITERT_BATTERY"] = "1"
    bat_env["LITERT_BATTERY_GPU"] = "1"
    rc_bat = _run_step(
        go_bin,
        ["test", "-tags", "litertprofile", "-race", "-v", "-count=1", "./tests/battery/..."],
        cwd=repo_dir.string,
        env=bat_env,
        timeout="900s",
    )
    print("RC_BAT=" + str(rc_bat))

    print("=== 5. GPU chaining example (examples/model-chain -gpu) ===")
    rc_chain = _run_step(
        go_bin,
        ["run", "./examples/model-chain", "-gpu"],
        cwd=repo_dir.string,
        env=rt_env,
        timeout="180s",
    )
    print("RC_CHAIN=" + str(rc_chain))

    rc_bench = "skip"
    if run_bench:
        print("=== 6. Benchmark CPU vs GPU (mobilenet_v3_small.tflite) ===")
        bench_model = model_dir / "bench_model.tflite"
        rc_mf = _run_step(
            go_bin,
            ["run", "./examples/modelfetch", "-model", bench_model_url, "-dir", model_dir.string, "-filename", "bench_model.tflite"],
            cwd=repo_dir.string,
            env=base_env,
            timeout="300s",
        )
        non_empty = rc_mf == 0 and bench_model.is_file() and os.try_exec("test", ["-s", bench_model.string], timeout="10s").ok
        if non_empty:
            print("--- CPU benchmark ---")
            rc_bcpu = _run_step(
                go_bin,
                ["run", "./examples/benchmark", "-model", bench_model.string, "-warmup", "5", "-iters", "50", "-threads", "4"],
                cwd=repo_dir.string,
                env=rt_env,
                timeout="300s",
            )
            print("--- GPU benchmark ---")
            rc_bgpu = _run_step(
                go_bin,
                ["run", "./examples/benchmark", "-model", bench_model.string, "-warmup", "5", "-iters", "50", "-gpu"],
                cwd=repo_dir.string,
                env=rt_env,
                timeout="300s",
            )
            rc_bench = "0" if (rc_bcpu == 0 and rc_bgpu == 0) else "1"
        else:
            rc_bench = "1"
        print("RC_BENCH=" + rc_bench)

    rc_fuzz = "skip"
    if run_fuzz:
        print("=== 7. Fuzz battery (9 targets, 5s each) ===")
        rc_f = 0
        for pkg, pattern in FUZZ_TARGETS:
            print("--- Fuzz " + pkg + " " + pattern + " ---")
            rc_t = _run_step(
                go_bin,
                ["test", "-fuzz=" + pattern, "-fuzztime=5s", pkg],
                cwd=repo_dir.string,
                env=rt_env,
                timeout="300s",
            )
            if rc_t != 0:
                rc_f = rc_t
                break
        rc_fuzz = str(rc_f)
        print("RC_FUZZ=" + rc_fuzz)

    summary = (
        "GCP_GPU_SUMMARY"
        + " hygiene=" + str(rc_hygiene)
        + " int=" + str(rc_int)
        + " e2e=" + str(rc_e2e)
        + " bat=" + str(rc_bat)
        + " fuzz=" + rc_fuzz
        + " chain=" + str(rc_chain)
        + " bench=" + rc_bench
    )
    print(summary)

    failed = (
        rc_hygiene != 0
        or rc_int != 0
        or rc_e2e != 0
        or rc_bat != 0
        or rc_chain != 0
        or (rc_fuzz != "skip" and rc_fuzz != "0")
        or (rc_bench != "skip" and rc_bench != "0")
    )
    if failed:
        os.exit(1)
