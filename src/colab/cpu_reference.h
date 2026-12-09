#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <cuda_fp16.h>

namespace csc485b
{
    namespace a3
    {
        namespace cpu
        {

            inline double to_double(half x) { return __half2float(x); }
            inline double to_double(float x) { return x; }
            inline double to_double(int x) { return x; }
            inline double to_double(std::int8_t x) { return x; }

            inline std::vector<half> random_half(std::size_t rows, std::size_t cols, unsigned seed)
            {
                std::mt19937 rng(seed);
                std::uniform_real_distribution<float> dist(-1.f, 1.f);
                std::vector<half> m(rows * cols);
                for (auto &x : m)
                    x = __float2half(dist(rng));
                return m;
            }

            inline std::vector<std::int8_t> random_int8(std::size_t rows, std::size_t cols, unsigned seed)
            {
                std::mt19937 rng(seed);
                std::uniform_int_distribution<int> dist(-128, 127);
                std::vector<std::int8_t> m(rows * cols);
                for (auto &x : m)
                    x = static_cast<std::int8_t>(dist(rng));
                return m;
            }

            inline std::vector<float> to_float(std::vector<half> const &m)
            {
                std::vector<float> f(m.size());
                for (std::size_t i = 0; i < m.size(); ++i)
                    f[i] = __half2float(m[i]);
                return f;
            }

            struct Entry
            {
                double c, scale;
            };

            template <typename In>
            Entry entry(std::vector<In> const &A, std::vector<In> const &B, std::size_t N, std::size_t K, std::size_t i, std::size_t j)
            {
                Entry e{0, 0};
                for (std::size_t k = 0; k < K; ++k)
                {
                    double const p = to_double(A[i * K + k]) * to_double(B[k * N + j]);
                    e.c += p;
                    e.scale += std::abs(p);
                }
                return e;
            }

            template <typename In>
            std::vector<Entry> gemm(std::vector<In> const &A, std::vector<In> const &B, std::size_t M, std::size_t N, std::size_t K)
            {
                std::vector<Entry> C(M * N, Entry{0, 0});
                for (std::size_t i = 0; i < M; ++i)
                {
                    for (std::size_t k = 0; k < K; ++k)
                    {
                        double const a = to_double(A[i * K + k]);
                        for (std::size_t j = 0; j < N; ++j)
                        {
                            double const p = a * to_double(B[k * N + j]);
                            C[i * N + j].c += p;
                            C[i * N + j].scale += std::abs(p);
                        }
                    }
                }
                return C;
            }

            inline double tolerance(float) { return 1e-4; }
            inline double tolerance(half) { return 1e-2; }
            inline double tolerance(int) { return 0; }

            template <typename Out>
            double relative_error(Out gpu, Entry const &ref)
            {
                double const diff = std::abs(to_double(gpu) - ref.c);
                return diff == 0 ? 0 : diff / ref.scale;
            }

        } // namespace cpu
    } // namespace a3
} // namespace csc485b
