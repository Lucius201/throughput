# Tensor-core GEMM: plain CUDA sources

The same code as `../throughput_colab.ipynb`, written out as plain files:

| File              | Contents                                                  |
| ----------------- | --------------------------------------------------------- |
| `cuda_common.h`   | `CUDA_CALL` error checking                                |
| `GEMM.hpp`        | A2 tiled baseline + WMMA tensor-core kernel (fp16, int8)  |
| `matrix.hpp`      | padded device matrices, pinned buffers, streamed pipeline |
| `cpu_reference.h` | random inputs, CPU GEMM, error check                      |
| `main.cu`         | correctness sweep, kernel benchmark, transfer benchmark   |

## Run on Colab from the terminal

Needs the [Colab CLI](https://pypi.org/project/google-colab-cli/) (`pip install google-colab-cli`), signed in.

```bash
cd src/cuda
./run_colab.sh                                                   # correctness + benchmark at 4096^3
./run_colab.sh M=8192 N=8192 K=8192 REPS=20 TESTS=0 BASELINE=0   # max-throughput run
./run_colab.sh --ncu --nsys                                      # also profile (Nsight Compute / Systems)
./run_colab.sh --help
```

The script runs `colab run --gpu T4`, which rents a fresh T4 VM, compiles with
`nvcc -O3 -lineinfo -std=c++20 -arch=sm_75` and runs the binary. The VM is released
afterwards, even when something fails. Pass `--keep` to leave it running as session
`throughput`, then stop it with `colab stop -s throughput`.

Settings (environment variables read by `main.cu`): `M`, `N`, `K` (default 4096),
`REPS` (10), `TESTS` (1), `BASELINE` (1), `STREAMS` (4), `CHUNKS` (8).

## Run on any CUDA machine (or in a Colab terminal)

```bash
nvcc -O3 -lineinfo -std=c++20 -arch=sm_75 main.cu -o gemm
./gemm
M=8192 N=8192 K=8192 REPS=20 TESTS=0 BASELINE=0 ./gemm
```
