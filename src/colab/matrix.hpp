#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cuda_common.h"
#include "GEMM.hpp"

namespace csc485b
{
    namespace a3
    {

        template <typename T>
        struct DeviceMatrix
        {
            std::size_t rows, cols;
            std::size_t padded_rows, padded_cols;
            T *data;

            std::size_t bytes() const { return padded_rows * padded_cols * sizeof(T); }
            T *row(std::size_t r) const { return data + r * padded_cols; }
        };

        template <typename T>
        DeviceMatrix<T> allocate(std::size_t rows, std::size_t cols, std::size_t row_multiple, std::size_t col_multiple)
        {
            DeviceMatrix<T> m{rows, cols, round_up(rows, row_multiple), round_up(cols, col_multiple), nullptr};
            CUDA_CALL(cudaMalloc((void **)&m.data, m.bytes()));
            CUDA_CALL(cudaMemset(m.data, 0, m.bytes()));
            // the memset runs on the legacy stream, which the non-blocking streams do not wait for:
            // finish it now so it can never overwrite a later asynchronous upload
            CUDA_CALL(cudaDeviceSynchronize());
            return m;
        }

        template <typename In>
        DeviceMatrix<In> allocate_A(std::size_t M, std::size_t K) { return allocate<In>(M, K, PAD_MN, PAD_K); }
        template <typename In>
        DeviceMatrix<In> allocate_B(std::size_t K, std::size_t N) { return allocate<In>(K, N, PAD_K, PAD_MN); }
        template <typename Out>
        DeviceMatrix<Out> allocate_C(std::size_t M, std::size_t N) { return allocate<Out>(M, N, PAD_MN, PAD_MN); }

        template <typename T>
        void free_matrix(DeviceMatrix<T> &m)
        {
            CUDA_CALL(cudaFree(m.data));
            m.data = nullptr;
        }

        template <typename T>
        void upload_rows(DeviceMatrix<T> const &d, T const *host, std::size_t first_row, std::size_t count, cudaStream_t stream = nullptr)
        {
            if (count == 0)
                return;
            std::size_t const width = d.cols * sizeof(T);
            T const *src = host + first_row * d.cols;
            if (stream)
                CUDA_CALL(cudaMemcpy2DAsync(d.row(first_row), d.padded_cols * sizeof(T), src, width, width, count, cudaMemcpyHostToDevice, stream));
            else
                CUDA_CALL(cudaMemcpy2D(d.row(first_row), d.padded_cols * sizeof(T), src, width, width, count, cudaMemcpyHostToDevice));
        }

        template <typename T>
        void download_rows(DeviceMatrix<T> const &d, T *host, std::size_t first_row, std::size_t count, cudaStream_t stream = nullptr)
        {
            if (count == 0)
                return;
            std::size_t const width = d.cols * sizeof(T);
            T *dst = host + first_row * d.cols;
            if (stream)
                CUDA_CALL(cudaMemcpy2DAsync(dst, width, d.row(first_row), d.padded_cols * sizeof(T), width, count, cudaMemcpyDeviceToHost, stream));
            else
                CUDA_CALL(cudaMemcpy2D(dst, width, d.row(first_row), d.padded_cols * sizeof(T), width, count, cudaMemcpyDeviceToHost));
        }

        template <typename T>
        void upload(DeviceMatrix<T> const &d, T const *host) { upload_rows(d, host, 0, d.rows); }
        template <typename T>
        void download(DeviceMatrix<T> const &d, T *host) { download_rows(d, host, 0, d.rows); }

        template <typename T>
        struct PinnedBuffer
        {
            T *data = nullptr;
            std::size_t size = 0;

            explicit PinnedBuffer(std::size_t n) : size(n) { CUDA_CALL(cudaMallocHost((void **)&data, n * sizeof(T))); }
            PinnedBuffer(std::vector<T> const &v) : PinnedBuffer(v.size()) { std::copy(v.begin(), v.end(), data); }
            ~PinnedBuffer()
            {
                if (data)
                    cudaFreeHost(data);
            }
            PinnedBuffer(PinnedBuffer const &) = delete;
            PinnedBuffer &operator=(PinnedBuffer const &) = delete;
        };

        namespace gpu
        {

            template <typename In, typename Acc>
            void gemm_streamed(In const *hA, In const *hB, Acc *hC,
                               DeviceMatrix<In> const &dA, DeviceMatrix<In> const &dB, DeviceMatrix<Acc> const &dC,
                               std::vector<cudaStream_t> const &streams, std::size_t chunks)
            {
                std::size_t const M = dA.rows;

                cudaEvent_t b_ready;
                CUDA_CALL(cudaEventCreateWithFlags(&b_ready, cudaEventDisableTiming));
                upload_rows(dB, hB, 0, dB.rows, streams[0]);
                CUDA_CALL(cudaEventRecord(b_ready, streams[0]));
                for (std::size_t s = 1; s < streams.size(); ++s)
                {
                    CUDA_CALL(cudaStreamWaitEvent(streams[s], b_ready, 0));
                }

                std::size_t const panel = round_up((M + chunks - 1) / chunks, PAD_MN);
                std::size_t c = 0;
                for (std::size_t r0 = 0; r0 < M; r0 += panel, ++c)
                {
                    cudaStream_t const stream = streams[c % streams.size()];
                    std::size_t const rows = std::min(panel, M - r0);
                    std::size_t const padded_rows = round_up(rows, PAD_MN);

                    upload_rows(dA, hA, r0, rows, stream);
                    gemm_tensor_cores(dA.row(r0), dB.data, dC.row(r0),
                                      static_cast<int>(padded_rows), static_cast<int>(dC.padded_cols), static_cast<int>(dA.padded_cols), stream);
                    download_rows(dC, hC, r0, rows, stream);
                }

                CUDA_CALL(cudaEventDestroy(b_ready));
            }

        } // namespace gpu
    } // namespace a3
} // namespace csc485b
