#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cuda_common.h"
#include "GEMM.hpp"
#include "matrix.hpp"
#include "cpu_reference.h"

namespace a3 = csc485b::a3;
using a3::cpu::Entry;
using int8 = std::int8_t;
using Positions = std::vector<std::pair<std::size_t, std::size_t>>;

/** Every GEMM version has this signature: (A, B, C, M, N, K, stream), all on padded device data. */
template <typename In, typename Acc>
using Launcher = void (*)(In const *, In const *, Acc *, int, int, int, cudaStream_t);

// Settings, peaks and the device

/** Reads a non-negative integer setting from the environment, or returns the fallback. */
std::size_t env_or(char const *name, std::size_t fallback)
{
    char const *value = std::getenv(name);
    return value ? std::stoull(value) : fallback;
}

/** Peak operations per clock per SM on Turing (T4 / Turing whitepaper). */
constexpr double FP32_CUDA_CORE_OPS = 64 * 2;   // 64 fp32 cores x 1 FMA (2 ops)
constexpr double FP16_TENSOR_OPS = 8 * 64 * 2;  // 8 tensor cores x 64 FMA (2 ops)
constexpr double INT8_TENSOR_OPS = 8 * 128 * 2; // int8 runs at twice the fp16 rate

/** The slow A2 baseline is timed with REPS / 5 repetitions (at least 1) so the benchmark finishes quickly. */
constexpr std::size_t BASELINE_REPS_DIVISOR = 5;

struct Device
{
    int sms;
    double clock_hz;
};

/** Prints the GPU and its theoretical peaks, and returns what % of peak is computed from. */
Device describe_device()
{
    cudaDeviceProp prop;
    CUDA_CALL(cudaGetDeviceProperties(&prop, 0));
    int clock_khz;
    CUDA_CALL(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    Device const d{prop.multiProcessorCount, clock_khz * 1e3};
    double const peak = d.sms * d.clock_hz / 1e12;
    std::cout << "=== " << prop.name << ": " << d.sms << " SMs, max clock " << clock_khz / 1000 << " MHz, "
              << prop.asyncEngineCount << " copy engines, sm_" << prop.major << prop.minor << " ===\n"
              << std::fixed << std::setprecision(1)
              << "Peak: fp32 CUDA cores " << peak * FP32_CUDA_CORE_OPS << " TFLOP/s, fp16 tensor cores "
              << peak * FP16_TENSOR_OPS << " TFLOP/s, int8 tensor cores " << peak * INT8_TENSOR_OPS << " TOP/s\n"
              << std::defaultfloat << std::endl;
    return d;
}

/** Allowed relative error for results of type Out (see cpu::tolerance). */
template <typename Out>
double tolerance_for()
{
    return a3::cpu::tolerance(Out{});
}

// Resources that clean up after themselves

/** The three padded device matrices of one GEMM, freed when the object goes out of scope. */
template <typename In, typename Acc>
struct DeviceOperands
{
    a3::DeviceMatrix<In> A, B;
    a3::DeviceMatrix<Acc> C;

    DeviceOperands(std::size_t M, std::size_t N, std::size_t K)
        : A(a3::allocate_A<In>(M, K)), B(a3::allocate_B<In>(K, N)), C(a3::allocate_C<Acc>(M, N)) {}
    ~DeviceOperands()
    {
        a3::free_matrix(A);
        a3::free_matrix(B);
        a3::free_matrix(C);
    }
    DeviceOperands(DeviceOperands const &) = delete;
    DeviceOperands &operator=(DeviceOperands const &) = delete;

    /** Blocking upload of both inputs; the padding stays zero. */
    void upload(In const *hA, In const *hB)
    {
        a3::upload(A, hA);
        a3::upload(B, hB);
    }

    /** Enqueues one GEMM on the padded data. */
    void run(Launcher<In, Acc> gemm, cudaStream_t stream = 0)
    {
        gemm(A.data, B.data, C.data, static_cast<int>(C.padded_rows), static_cast<int>(C.padded_cols),
             static_cast<int>(A.padded_cols), stream);
    }
};

/** A set of non-blocking CUDA streams, destroyed when the object goes out of scope. */
struct Streams
{
    std::vector<cudaStream_t> list;

    explicit Streams(std::size_t n) : list(n)
    {
        for (auto &s : list)
            CUDA_CALL(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }
    ~Streams()
    {
        for (auto &s : list)
            cudaStreamDestroy(s);
    }
    Streams(Streams const &) = delete;
    Streams &operator=(Streams const &) = delete;
};

/** Random inputs of one problem size, in every element type the GEMM versions use. */
struct Inputs
{
    std::vector<half> Ah, Bh;  // fp16 tensor-core versions
    std::vector<int8> Ai, Bi;  // int8 tensor-core version
    std::vector<float> Af, Bf; // the same values as Ah, Bh, for the fp32 A2 baseline
};

/** Draws A (M x K) and B (K x N) with seeds seed .. seed + 3. */
Inputs make_inputs(std::size_t M, std::size_t N, std::size_t K, unsigned seed)
{
    Inputs in;
    in.Ah = a3::cpu::random_half(M, K, seed);
    in.Bh = a3::cpu::random_half(K, N, seed + 1);
    in.Ai = a3::cpu::random_int8(M, K, seed + 2);
    in.Bi = a3::cpu::random_int8(K, N, seed + 3);
    in.Af = a3::cpu::to_float(in.Ah);
    in.Bf = a3::cpu::to_float(in.Bh);
    return in;
}

// Correctness sweep

/** Uploads A and B with padding, runs one GEMM version, and downloads C. */
template <typename In, typename Acc>
std::vector<Acc> run_once(Launcher<In, Acc> gemm, std::vector<In> const &A, std::vector<In> const &B,
                          std::size_t M, std::size_t N, std::size_t K)
{
    DeviceOperands<In, Acc> d(M, N, K);
    d.upload(A.data(), B.data());
    d.run(gemm);

    std::vector<Acc> C(M * N);
    a3::download(d.C, C.data()); // a blocking copy on the default stream also waits for the kernel
    return C;
}

/** The same product, through the pinned-memory, multi-stream pipeline. */
template <typename In, typename Acc>
std::vector<Acc> run_streamed(std::vector<In> const &A, std::vector<In> const &B,
                              std::size_t M, std::size_t N, std::size_t K, std::size_t num_streams, std::size_t chunks)
{
    a3::PinnedBuffer<In> hA(A), hB(B);
    a3::PinnedBuffer<Acc> hC(M * N);
    DeviceOperands<In, Acc> d(M, N, K);
    Streams streams(num_streams);

    a3::gpu::gemm_streamed(hA.data, hB.data, hC.data, d.A, d.B, d.C, streams.list, chunks);
    CUDA_CALL(cudaDeviceSynchronize());
    CHECK_ERROR("gemm_streamed");
    return std::vector<Acc>(hC.data, hC.data + M * N);
}

/** Largest error over all entries, relative to sum_k |a_ik b_kj| (see cpu::relative_error). */
template <typename Out>
double max_error(std::vector<Out> const &C, std::vector<Entry> const &ref)
{
    double worst = 0;
    for (std::size_t i = 0; i < C.size(); ++i)
        worst = std::max(worst, a3::cpu::relative_error(C[i], ref[i]));
    return worst;
}

/**
 * Checks all six versions against the CPU on many shapes, including ones that
 * are not multiples of the tiles (so the padding is exercised) and tiny ones.
 */
bool correctness_sweep(std::size_t num_streams, std::size_t chunks)
{
    struct Shape
    {
        std::size_t M, N, K;
    };
    std::vector<Shape> const shapes{{1, 1, 1}, {5, 7, 3}, {16, 16, 16}, {17, 33, 65}, {100, 1, 300}, {1, 200, 50}, {128, 128, 64}, {129, 257, 100}, {300, 500, 1000}, {640, 384, 1024}, {1000, 1000, 333}};

    std::cout << "=== Correctness sweep: GPU vs CPU reference (max error relative to sum|a*b|) ===\n"
              << std::scientific << std::setprecision(1);
    bool all_correct = true;
    unsigned seed = 1;
    for (auto const &[M, N, K] : shapes)
    {
        Inputs const in = make_inputs(M, N, K, seed);
        seed += 4;
        auto const ref_h = a3::cpu::gemm(in.Ah, in.Bh, M, N, K);
        auto const ref_i = a3::cpu::gemm(in.Ai, in.Bi, M, N, K);

        // prints "name ok (max error)" and remembers any failure
        auto check = [&](char const *name, auto const &C, std::vector<Entry> const &ref)
        {
            using Out = typename std::decay_t<decltype(C)>::value_type;
            double const err = max_error(C, ref);
            bool const ok = err <= tolerance_for<Out>();
            all_correct = all_correct && ok;
            std::cout << "  " << name << (ok ? " ok " : " FAIL ") << "(" << err << ")";
        };

        std::cout << std::setw(4) << M << " x" << std::setw(4) << N << " x" << std::setw(4) << K << " |";
        check("fp32 cores", run_once<float, float>(a3::gpu::gemm_cuda_cores<float>, in.Af, in.Bf, M, N, K), ref_h);
        check("| f16->f32", run_once<half, float>(a3::gpu::gemm_tensor_cores<half, float>, in.Ah, in.Bh, M, N, K), ref_h);
        check("f16->f16", run_once<half, half>(a3::gpu::gemm_tensor_cores<half, half>, in.Ah, in.Bh, M, N, K), ref_h);
        check("int8", run_once<int8, int>(a3::gpu::gemm_tensor_cores<int8, int>, in.Ai, in.Bi, M, N, K), ref_i);
        check("| streamed f16->f32", run_streamed<half, float>(in.Ah, in.Bh, M, N, K, num_streams, chunks), ref_h);
        check("streamed int8", run_streamed<int8, int>(in.Ai, in.Bi, M, N, K, num_streams, chunks), ref_i);
        std::cout << std::endl;
    }
    std::cout << std::defaultfloat << (all_correct ? "All checks passed." : "SOME CHECKS FAILED!") << "\n"
              << std::endl;
    return all_correct;
}

// Kernel benchmark (data already on the GPU)

/** The four corners plus `count` random positions, for spot checks of the big result (a full CPU check would take minutes). */
Positions spot_positions(std::size_t M, std::size_t N, std::size_t count = 2048)
{
    std::mt19937 rng(485);
    Positions pos{{0, 0}, {0, N - 1}, {M - 1, 0}, {M - 1, N - 1}};
    for (std::size_t p = 0; p < count; ++p)
        pos.emplace_back(rng() % M, rng() % N);
    return pos;
}

/** CPU reference values at the spot-check positions. */
template <typename In>
std::vector<Entry> spot_reference(std::vector<In> const &A, std::vector<In> const &B,
                                  std::size_t N, std::size_t K, Positions const &pos)
{
    std::vector<Entry> ref;
    for (auto const &[i, j] : pos)
        ref.push_back(a3::cpu::entry(A, B, N, K, i, j));
    return ref;
}

/** Largest relative error at the spot-check positions. */
template <typename Out>
double spot_error(std::vector<Out> const &C, std::size_t N, Positions const &pos, std::vector<Entry> const &ref)
{
    double worst = 0;
    for (std::size_t p = 0; p < pos.size(); ++p)
        worst = std::max(worst, a3::cpu::relative_error(C[pos[p].first * N + pos[p].second], ref[p]));
    return worst;
}

struct KernelResult
{
    std::string name;
    double ms, ops_per_s, per_sm, percent_of_peak, error;
    bool correct;
};

/**
 * Times one version on data that is already on the device (kernel only, no
 * transfers): one warm-up launch, then `reps` back-to-back launches between two CUDA events.
 */
template <typename In, typename Acc>
KernelResult bench_kernel(std::string const &name, Launcher<In, Acc> gemm, double peak_ops_per_clock_per_sm,
                          Device const &dev, std::vector<In> const &A, std::vector<In> const &B,
                          std::size_t M, std::size_t N, std::size_t K, std::size_t reps,
                          Positions const &pos, std::vector<Entry> const &ref)
{
    DeviceOperands<In, Acc> d(M, N, K);
    d.upload(A.data(), B.data());
    d.run(gemm); // warm-up (also lets the clock ramp up)

    cudaEvent_t start, end;
    CUDA_CALL(cudaEventCreate(&start));
    CUDA_CALL(cudaEventCreate(&end));
    CUDA_CALL(cudaEventRecord(start));
    for (std::size_t r = 0; r < reps; ++r)
        d.run(gemm);
    CUDA_CALL(cudaEventRecord(end));
    CUDA_CALL(cudaEventSynchronize(end));
    float total_ms;
    CUDA_CALL(cudaEventElapsedTime(&total_ms, start, end));
    CUDA_CALL(cudaEventDestroy(start));
    CUDA_CALL(cudaEventDestroy(end));

    std::vector<Acc> C(M * N);
    a3::download(d.C, C.data());

    KernelResult r;
    r.name = name;
    r.ms = total_ms / reps;
    r.ops_per_s = 2.0 * M * N * K / (r.ms * 1e-3); // one multiply + one add per (i, j, k)
    r.per_sm = r.ops_per_s / dev.sms;
    r.percent_of_peak = 100 * r.ops_per_s / (peak_ops_per_clock_per_sm * dev.sms * dev.clock_hz);
    r.error = spot_error(C, N, pos, ref);
    r.correct = r.error <= tolerance_for<Acc>();
    return r;
}

bool benchmark_kernels(Device const &dev, Inputs const &in, std::size_t M, std::size_t N, std::size_t K,
                       std::size_t reps, bool baseline)
{
    std::size_t const baseline_reps = std::max<std::size_t>(reps / BASELINE_REPS_DIVISOR, 1);
    std::cout << "=== Kernel benchmark: " << M << " x " << N << " x " << K << ", " << reps << " timed reps";
    if (baseline)
        std::cout << " (" << baseline_reps << " for the A2 baseline)";
    std::cout << " after a warm-up, data already on the GPU ===\n";

    Positions const pos = spot_positions(M, N);
    auto const ref_h = spot_reference(in.Ah, in.Bh, N, K, pos);
    auto const ref_i = spot_reference(in.Ai, in.Bi, N, K, pos);

    std::optional<KernelResult> a2; // the "vs A2" column divides by this time
    if (baseline)
        a2 = bench_kernel<float, float>("A2 tiled fp32 (CUDA cores)", a3::gpu::gemm_cuda_cores<float>,
                                        FP32_CUDA_CORE_OPS, dev, in.Af, in.Bf, M, N, K, baseline_reps, pos, ref_h);

    std::vector<KernelResult> results;
    if (a2)
        results.push_back(*a2);
    results.push_back(bench_kernel<half, float>("WMMA fp16 -> fp32 acc", a3::gpu::gemm_tensor_cores<half, float>,
                                                FP16_TENSOR_OPS, dev, in.Ah, in.Bh, M, N, K, reps, pos, ref_h));
    results.push_back(bench_kernel<half, half>("WMMA fp16 -> fp16 acc", a3::gpu::gemm_tensor_cores<half, half>,
                                               FP16_TENSOR_OPS, dev, in.Ah, in.Bh, M, N, K, reps, pos, ref_h));
    results.push_back(bench_kernel<int8, int>("WMMA int8 -> int32 acc", a3::gpu::gemm_tensor_cores<int8, int>,
                                              INT8_TENSOR_OPS, dev, in.Ai, in.Bi, M, N, K, reps, pos, ref_i));

    std::cout << std::fixed << std::left << std::setw(28) << "version" << std::right
              << std::setw(10) << "ms" << std::setw(14) << "T(FL)OP/s" << std::setw(16) << "G(FL)OP/s/SM"
              << std::setw(10) << "% peak" << std::setw(10) << "vs A2" << "  correct (max err)\n";
    bool all_correct = true;
    for (auto const &r : results)
    {
        all_correct = all_correct && r.correct;
        std::cout << std::left << std::setw(28) << r.name << std::right
                  << std::setprecision(2) << std::setw(10) << r.ms << std::setw(14) << r.ops_per_s / 1e12
                  << std::setprecision(1) << std::setw(16) << r.per_sm / 1e9 << std::setw(9) << r.percent_of_peak << "%";
        if (a2)
            std::cout << std::setw(9) << a2->ms / r.ms << "x";
        else
            std::cout << std::setw(10) << "-";
        std::cout << "  " << (r.correct ? "yes" : "NO ") << " (" << std::scientific << r.error << ")" << std::fixed << "\n";
    }
    std::cout << std::defaultfloat << std::endl;
    return all_correct;
}

// End-to-end benchmark (including host <-> device transfers)

/** Wall-clock milliseconds of fn() followed by a device synchronisation, averaged over reps after one warm-up. */
template <typename Fn>
double time_ms(Fn &&fn, std::size_t reps)
{
    fn();
    CUDA_CALL(cudaDeviceSynchronize());
    auto const start = std::chrono::steady_clock::now();
    for (std::size_t r = 0; r < reps; ++r)
    {
        fn();
        CUDA_CALL(cudaDeviceSynchronize());
    }
    auto const end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count() / reps;
}

/**
 * One full C = A * B including the copies, timed four ways: the kernel alone,
 * pageable memory + blocking copies, pinned memory + blocking copies, and
 * pinned memory + the multi-stream pipeline (copies overlap with compute).
 * Every version computes each element the same way, so the results must match bit for bit.
 */
template <typename In, typename Acc>
bool bench_transfers(std::string const &name, std::vector<In> const &A, std::vector<In> const &B,
                     std::size_t M, std::size_t N, std::size_t K, std::size_t reps, std::size_t num_streams, std::size_t chunks)
{
    DeviceOperands<In, Acc> d(M, N, K);
    std::vector<Acc> C_pageable(M * N); // ordinary (pageable) host memory
    a3::PinnedBuffer<In> pA(A), pB(B);  // pinned (page-locked) host memory
    a3::PinnedBuffer<Acc> pC(M * N), pC_streamed(M * N);
    Streams streams(num_streams);

    auto kernel = [&]
    { d.run(a3::gpu::gemm_tensor_cores<In, Acc>); };
    // upload, multiply, download: blocking copies on the default stream, one after the other
    auto synchronous = [&](In const *hA, In const *hB, Acc *hC)
    {
        d.upload(hA, hB);
        kernel();
        a3::download(d.C, hC);
    };

    double const kernel_ms = time_ms(kernel, reps);
    double const pageable_ms = time_ms([&]
                                       { synchronous(A.data(), B.data(), C_pageable.data()); }, reps);
    double const pinned_ms = time_ms([&]
                                     { synchronous(pA.data, pB.data, pC.data); }, reps);
    double const streamed_ms = time_ms([&]
                                       { a3::gpu::gemm_streamed(pA.data, pB.data, pC_streamed.data,
                                                                d.A, d.B, d.C, streams.list, chunks); }, reps);

    std::size_t const bytes = M * N * sizeof(Acc);
    bool const same = std::memcmp(C_pageable.data(), pC.data, bytes) == 0 &&
                      std::memcmp(C_pageable.data(), pC_streamed.data, bytes) == 0;

    double const ops = 2.0 * M * N * K;
    double const mb = ((M * K + K * N) * sizeof(In) + M * N * sizeof(Acc)) / 1e6;
    std::cout << name << " (" << std::fixed << std::setprecision(0) << mb << " MB moved):\n"
              << std::setprecision(2);
    auto row = [&](std::string const &label, double ms)
    {
        std::cout << "  " << std::left << std::setw(40) << label << std::right << std::setw(9) << ms << " ms"
                  << std::setw(9) << ops / (ms * 1e-3) / 1e12 << " T(FL)OP/s" << std::setw(8) << pageable_ms / ms << "x\n";
    };
    row("kernel only (1 launch + sync per rep)", kernel_ms);
    row("pageable, blocking copies", pageable_ms);
    row("pinned, blocking copies", pinned_ms);
    row("pinned, " + std::to_string(num_streams) + " streams, " + std::to_string(chunks) + " chunks", streamed_ms);
    std::cout << "  results identical: " << (same ? "yes" : "NO") << std::defaultfloat << "\n";
    return same;
}

bool benchmark_transfers(Inputs const &in, std::size_t M, std::size_t N, std::size_t K, std::size_t reps,
                         std::size_t num_streams, std::size_t chunks)
{
    std::cout << "=== End-to-end benchmark incl. transfers: " << M << " x " << N << " x " << K << " (speed-up vs pageable) ===\n";
    bool ok = bench_transfers<half, float>("WMMA fp16 -> fp32 acc", in.Ah, in.Bh, M, N, K, reps, num_streams, chunks);
    ok = bench_transfers<half, half>("WMMA fp16 -> fp16 acc", in.Ah, in.Bh, M, N, K, reps, num_streams, chunks) && ok;
    ok = bench_transfers<int8, int>("WMMA int8 -> int32 acc", in.Ai, in.Bi, M, N, K, reps, num_streams, chunks) && ok;
    std::cout << std::endl;
    return ok;
}

int main()
{
    std::size_t const M = env_or("M", 4096), N = env_or("N", 4096), K = env_or("K", 4096);
    std::size_t const reps = std::max<std::size_t>(env_or("REPS", 10), 1);
    std::size_t const num_streams = std::max<std::size_t>(env_or("STREAMS", 4), 1);
    std::size_t const chunks = std::max<std::size_t>(env_or("CHUNKS", 8), 1);

    Device const dev = describe_device();

    bool correct = true;
    if (env_or("TESTS", 1))
        correct = correctness_sweep(num_streams, chunks);

    Inputs const in = make_inputs(M, N, K, 101); // the same inputs for both benchmarks
    correct = benchmark_kernels(dev, in, M, N, K, reps, env_or("BASELINE", 1) != 0) && correct;
    correct = benchmark_transfers(in, M, N, K, reps, num_streams, chunks) && correct;

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
