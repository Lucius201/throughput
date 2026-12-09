"""
Runs on the Colab VM (sent there by run_colab.sh through `colab run`).

run_colab.sh puts a `SOURCES = {filename: text}` line in front of this file, so the
CUDA sources travel inside the one script that `colab run` uploads. This driver
writes them to /content/gemm, compiles them with nvcc and runs the steps listed in
GEMM_STEPS (run, ncu, nsys). Benchmark settings (M, N, K, REPS, TESTS, BASELINE,
STREAMS, CHUNKS) arrive as environment variables and are read by main.cu.
"""

import os
import subprocess
import sys

WORKDIR = os.environ.get("GEMM_WORKDIR", "/content/gemm")
NVCC = ["nvcc", "-O3", "-lineinfo", "-std=c++20", "-arch=sm_75", "main.cu", "-o", "gemm"]
NCU = [
    "ncu",
    "--kernel-name",
    "regex:gemm_wmma",
    "--launch-count",
    "6",
    "--section",
    "SpeedOfLight",
    "--section",
    "Occupancy",
    "--section",
    "LaunchStats",
    "--section",
    "ComputeWorkloadAnalysis",
    "--metrics",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "./gemm",
]
NSYS = ["nsys", "profile", "--stats=true", "--force-overwrite", "true", "-o", "timeline", "./gemm"]


def sh(cmd, **overrides):
    """Runs cmd in WORKDIR and prints its output line by line (a kernel does not show child stdout)."""
    env = dict(os.environ, **overrides)
    print("\n$ " + " ".join([f"{k}={v}" for k, v in overrides.items()] + cmd), flush=True)
    try:
        proc = subprocess.Popen(cmd, cwd=WORKDIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except FileNotFoundError:
        print(f"{cmd[0]}: not installed on this runtime", flush=True)
        return 127
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def main():
    os.makedirs(WORKDIR, exist_ok=True)
    for name, text in SOURCES.items():
        with open(os.path.join(WORKDIR, name), "w") as f:
            f.write(text)

    sh(["nvidia-smi"])
    sh(["nvcc", "--version"])
    rc = sh(NVCC)
    if rc != 0:
        sys.exit(rc)

    steps = [s for s in os.environ.get("GEMM_STEPS", "run").split(",") if s]
    failed = 0
    for step in steps:
        if step == "run":
            rc = sh(["./gemm"])
        elif step == "ncu":
            rc = sh(NCU, REPS="1", TESTS="0", BASELINE="0")
        elif step == "nsys":
            rc = sh(NSYS, TESTS="0", BASELINE="0")
        else:
            print(f"unknown step: {step}", flush=True)
            rc = 2
        failed = failed or rc
    sys.exit(failed)


main()
