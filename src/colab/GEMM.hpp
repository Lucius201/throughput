#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_fp16.h>
#include <mma.h>

#include "cuda_common.h"

namespace csc485b
{
    namespace a3
    {

        constexpr std::size_t PAD_MN = 128;
        constexpr std::size_t PAD_K = 64;

        inline std::size_t round_up(std::size_t x, std::size_t multiple)
        {
            return (x + multiple - 1) / multiple * multiple;
        }

        namespace gpu
        {

            constexpr int TILE = 16;

            template <typename T>
            __global__ void gemm_tiled_kernel(T const *A, T const *B, T *C, int M, int N, int K)
            {
                __shared__ T a_tile[TILE][TILE];
                __shared__ T b_tile[TILE][TILE];

                int const tx = threadIdx.x;
                int const ty = threadIdx.y;
                int const i = blockIdx.y * TILE + ty;
                int const j = blockIdx.x * TILE + tx;

                T sum = 0;
                for (int k0 = 0; k0 < K; k0 += TILE)
                {
                    a_tile[ty][tx] = (i < M && k0 + tx < K) ? A[static_cast<std::size_t>(i) * K + k0 + tx] : T(0);
                    b_tile[ty][tx] = (k0 + ty < K && j < N) ? B[static_cast<std::size_t>(k0 + ty) * N + j] : T(0);
                    __syncthreads();

#pragma unroll
                    for (int k = 0; k < TILE; ++k)
                    {
                        sum += a_tile[ty][k] * b_tile[k][tx];
                    }
                    __syncthreads();
                }

                if (i < M && j < N)
                {
                    C[static_cast<std::size_t>(i) * N + j] = sum;
                }
            }

            namespace wmma = nvcuda::wmma;

            constexpr int BLOCK_M = 128;
            constexpr int BLOCK_N = 128;
            constexpr int BLOCK_K_BYTES = 64;
            constexpr int WARPS_M = 2;
            constexpr int WARPS_N = 4;
            constexpr int WARP_M = BLOCK_M / WARPS_M;
            constexpr int WARP_N = BLOCK_N / WARPS_N;
            constexpr int FRAG = 16;
            constexpr int FRAGS_M = WARP_M / FRAG;
            constexpr int FRAGS_N = WARP_N / FRAG;
            constexpr int WMMA_THREADS = 32 * WARPS_M * WARPS_N;
            constexpr int SKEW_BYTES = 16;

            static_assert(BLOCK_M == PAD_MN && BLOCK_N == PAD_MN, "host padding must match the block tile");
            static_assert(BLOCK_K_BYTES <= PAD_K, "host K padding must cover one K step for int8");

            // Requires M, N multiples of 128 and K a multiple of 64; the host zero-pads every matrix to that.
            template <typename In, typename Acc>
            __global__ void __launch_bounds__(WMMA_THREADS, 2)
                gemm_wmma_kernel(In const *__restrict__ A, In const *__restrict__ B, Acc *__restrict__ C, int M, int N, int K)
            {
                constexpr int BLOCK_K = BLOCK_K_BYTES / sizeof(In);
                constexpr int A_LD = BLOCK_K + SKEW_BYTES / sizeof(In);
                constexpr int B_LD = BLOCK_N + SKEW_BYTES / sizeof(In);
                constexpr int VEC = 16 / sizeof(In);
                constexpr int A_VECS_PER_ROW = BLOCK_K / VEC;
                constexpr int B_VECS_PER_ROW = BLOCK_N / VEC;
                constexpr int A_LOADS = BLOCK_M * A_VECS_PER_ROW / WMMA_THREADS;
                constexpr int B_LOADS = BLOCK_K * B_VECS_PER_ROW / WMMA_THREADS;
                static_assert(A_LOADS * WMMA_THREADS == BLOCK_M * A_VECS_PER_ROW, "A tile must split evenly");
                static_assert(B_LOADS * WMMA_THREADS == BLOCK_K * B_VECS_PER_ROW, "B tile must split evenly");

                __shared__ __align__(128) In a_tile[BLOCK_M * A_LD];
                __shared__ __align__(128) In b_tile[BLOCK_K * B_LD];

                int const warp = threadIdx.x / 32;
                int const warp_m = warp / WARPS_N;
                int const warp_n = warp % WARPS_N;
                int const block_row = blockIdx.y * BLOCK_M;
                int const block_col = blockIdx.x * BLOCK_N;

                A += static_cast<std::size_t>(block_row) * K;
                B += block_col;

                wmma::fragment<wmma::accumulator, FRAG, FRAG, FRAG, Acc> acc[FRAGS_M][FRAGS_N];
#pragma unroll
                for (int i = 0; i < FRAGS_M; ++i)
#pragma unroll
                    for (int j = 0; j < FRAGS_N; ++j)
                        wmma::fill_fragment(acc[i][j], Acc(0));

                uint4 a_next[A_LOADS];
                uint4 b_next[B_LOADS];

                auto load_global = [&](int k0)
                {
#pragma unroll
                    for (int l = 0; l < A_LOADS; ++l)
                    {
                        int const v = threadIdx.x + l * WMMA_THREADS;
                        int const r = v / A_VECS_PER_ROW, c = (v % A_VECS_PER_ROW) * VEC;
                        a_next[l] = *reinterpret_cast<uint4 const *>(A + static_cast<std::size_t>(r) * K + k0 + c);
                    }
#pragma unroll
                    for (int l = 0; l < B_LOADS; ++l)
                    {
                        int const v = threadIdx.x + l * WMMA_THREADS;
                        int const r = v / B_VECS_PER_ROW, c = (v % B_VECS_PER_ROW) * VEC;
                        b_next[l] = *reinterpret_cast<uint4 const *>(B + static_cast<std::size_t>(k0 + r) * N + c);
                    }
                };

                auto store_shared = [&]()
                {
#pragma unroll
                    for (int l = 0; l < A_LOADS; ++l)
                    {
                        int const v = threadIdx.x + l * WMMA_THREADS;
                        int const r = v / A_VECS_PER_ROW, c = (v % A_VECS_PER_ROW) * VEC;
                        *reinterpret_cast<uint4 *>(a_tile + r * A_LD + c) = a_next[l];
                    }
#pragma unroll
                    for (int l = 0; l < B_LOADS; ++l)
                    {
                        int const v = threadIdx.x + l * WMMA_THREADS;
                        int const r = v / B_VECS_PER_ROW, c = (v % B_VECS_PER_ROW) * VEC;
                        *reinterpret_cast<uint4 *>(b_tile + r * B_LD + c) = b_next[l];
                    }
                };

                load_global(0);
                for (int k0 = 0; k0 < K; k0 += BLOCK_K)
                {
                    store_shared();
                    __syncthreads();

                    // prefetch the next K tile into registers while the tensor cores work on this one
                    if (k0 + BLOCK_K < K)
                        load_global(k0 + BLOCK_K);

#pragma unroll
                    for (int kk = 0; kk < BLOCK_K; kk += FRAG)
                    {
                        wmma::fragment<wmma::matrix_b, FRAG, FRAG, FRAG, In, wmma::row_major> b_frag[FRAGS_N];
#pragma unroll
                        for (int j = 0; j < FRAGS_N; ++j)
                        {
                            wmma::load_matrix_sync(b_frag[j], b_tile + kk * B_LD + warp_n * WARP_N + j * FRAG, B_LD);
                        }
#pragma unroll
                        for (int i = 0; i < FRAGS_M; ++i)
                        {
                            wmma::fragment<wmma::matrix_a, FRAG, FRAG, FRAG, In, wmma::row_major> a_frag;
                            wmma::load_matrix_sync(a_frag, a_tile + (warp_m * WARP_M + i * FRAG) * A_LD + kk, A_LD);
#pragma unroll
                            for (int j = 0; j < FRAGS_N; ++j)
                            {
                                wmma::mma_sync(acc[i][j], a_frag, b_frag[j], acc[i][j]);
                            }
                        }
                    }
                    __syncthreads();
                }

#pragma unroll
                for (int i = 0; i < FRAGS_M; ++i)
                {
#pragma unroll
                    for (int j = 0; j < FRAGS_N; ++j)
                    {
                        std::size_t const row = block_row + warp_m * WARP_M + i * FRAG;
                        std::size_t const col = block_col + warp_n * WARP_N + j * FRAG;
                        wmma::store_matrix_sync(C + row * N + col, acc[i][j], N, wmma::mem_row_major);
                    }
                }
            }

            template <typename T>
            inline void gemm_cuda_cores(T const *A, T const *B, T *C, int M, int N, int K, cudaStream_t stream = 0)
            {
                dim3 const blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
                gemm_tiled_kernel<<<blocks, dim3(TILE, TILE), 0, stream>>>(A, B, C, M, N, K);
                CHECK_ERROR("gemm_tiled_kernel");
            }

            template <typename In, typename Acc>
            inline void gemm_tensor_cores(In const *A, In const *B, Acc *C, int M, int N, int K, cudaStream_t stream = 0)
            {
                static_assert((std::is_same_v<In, half> && (std::is_same_v<Acc, float> || std::is_same_v<Acc, half>)) ||
                                  (std::is_same_v<In, std::int8_t> && std::is_same_v<Acc, int>),
                              "WMMA on sm_75 supports half->float, half->half and int8->int");
                if (M % BLOCK_M || N % BLOCK_N || K % PAD_K)
                {
                    printf("gemm_tensor_cores: %d x %d x %d is not padded to the block tile\n", M, N, K);
                    exit(EXIT_FAILURE);
                }
                dim3 const blocks(N / BLOCK_N, M / BLOCK_M);
                gemm_wmma_kernel<In, Acc><<<blocks, WMMA_THREADS, 0, stream>>>(A, B, C, M, N, K);
                CHECK_ERROR("gemm_wmma_kernel");
            }

        } // namespace gpu
    } // namespace a3
} // namespace csc485b
