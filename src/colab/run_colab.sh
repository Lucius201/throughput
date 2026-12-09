#!/usr/bin/env bash
# Compiles and runs the tensor-core GEMM on a fresh Colab T4 VM through the Colab CLI,
# then releases the VM (colab run cleans up even if the build or the run fails).
#
# Usage: ./run_colab.sh [--ncu] [--nsys] [--no-run] [--keep] [--gpu T4] [KEY=VALUE ...]
#
#   KEY=VALUE   benchmark settings read by main.cu: M, N, K, REPS, TESTS, BASELINE, STREAMS, CHUNKS
#   --ncu       also profile the WMMA kernels with Nsight Compute
#   --nsys      also record an Nsight Systems timeline (transfers vs compute)
#   --no-run    skip the plain benchmark run (only the profilers)
#   --keep      keep the VM afterwards as session "throughput" (stop it with: colab stop -s throughput)
#
# Examples:
#   ./run_colab.sh                                                      # correctness + benchmark at 4096^3
#   ./run_colab.sh M=8192 N=8192 K=8192 REPS=20 TESTS=0 BASELINE=0      # max-throughput run
#   ./run_colab.sh --no-run --ncu --nsys                                # profiling only
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
sources=(cuda_common.h GEMM.hpp matrix.hpp cpu_reference.h main.cu)

steps=()
run=1
gpu=T4
colab_args=()
envs=()
settings=()
while (($#)); do
    case "$1" in
        --ncu)    steps+=(ncu) ;;
        --nsys)   steps+=(nsys) ;;
        --no-run) run=0 ;;
        --keep)   colab_args+=(--keep -s throughput) ;;
        --gpu)    gpu="$2"; shift ;;
        -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *=*)      envs+=(--env "$1"); settings+=("$1") ;;
        *)        echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
((run)) && steps=(run "${steps[@]+"${steps[@]}"}")
((${#steps[@]})) || { echo "nothing to do: --no-run without --ncu or --nsys" >&2; exit 2; }

command -v colab >/dev/null || { echo "colab CLI not found: pip install google-colab-cli" >&2; exit 1; }

# One self-contained script: the sources as a Python dict, followed by the driver.
bundle="$(mktemp "${TMPDIR:-/tmp}/gemm_colab.XXXXXX")"
trap 'rm -f "$bundle"' EXIT
python3 - "$here" "${sources[@]}" > "$bundle" <<'EOF'
import os, sys
here, names = sys.argv[1], sys.argv[2:]
sources = {n: open(os.path.join(here, n)).read() for n in names}
print(f"SOURCES = {sources!r}")
print(open(os.path.join(here, "colab_driver.py")).read())
EOF
mv "$bundle" "$bundle.py"
bundle="$bundle.py"

steps_csv="$(IFS=,; echo "${steps[*]}")"
echo "[run_colab] GPU $gpu, steps: $steps_csv${settings[*]+, settings: ${settings[*]}}" >&2
exec_status=0
colab run --gpu "$gpu" --timeout 900 "${colab_args[@]+"${colab_args[@]}"}" \
    --env "GEMM_STEPS=$steps_csv" "${envs[@]+"${envs[@]}"}" "$bundle" || exec_status=$?
exit "$exec_status"
