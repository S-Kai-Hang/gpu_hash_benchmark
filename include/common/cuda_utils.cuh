#pragma once

#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                    cudaGetErrorString(err__));                                          \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

namespace bench {

struct BenchDomain {
    static constexpr char const* name{"gpu_hash_skew_bench"};
};

using NvtxRange = nvtx3::scoped_range_in<BenchDomain>;

#ifdef __CUDACC__
template <typename VecT = uint4>
__global__ void l2_flush_kernel(VecT* __restrict__ buf, size_t n_vec) {
    size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    size_t stride = gridDim.x * static_cast<size_t>(blockDim.x);
    for (size_t i = idx; i < n_vec; i += stride) {
        VecT v = buf[i];
        v.x ^= static_cast<uint32_t>(i);
        buf[i] = v;
    }
}
#endif

class L2CacheFlusher {
public:
    explicit L2CacheFlusher(int device_id = 0, double multiplier = 2.0, size_t min_mb = 128) {
        int l2_bytes = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device_id));
        size_t target_bytes = static_cast<size_t>(static_cast<double>(l2_bytes) * multiplier);
        size_t min_bytes = min_mb * 1024ULL * 1024ULL;
        bytes_ = target_bytes > min_bytes ? target_bytes : min_bytes;
        n_vec_ = bytes_ / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf_, n_vec_ * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_buf_, 0x5A, n_vec_ * sizeof(uint4)));
    }

    ~L2CacheFlusher() {
        if (d_buf_) cudaFree(d_buf_);
    }

    L2CacheFlusher(const L2CacheFlusher&) = delete;
    L2CacheFlusher& operator=(const L2CacheFlusher&) = delete;

    void flush(cudaStream_t stream = 0) const {
#ifdef __CUDACC__
        l2_flush_kernel<<<1024, 256, 0, stream>>>(d_buf_, n_vec_);
        CUDA_CHECK(cudaGetLastError());
#else
        (void)stream;
#endif
    }

    size_t bytes() const { return bytes_; }

private:
    uint4* d_buf_{nullptr};
    size_t bytes_{0};
    size_t n_vec_{0};
};

class CudaEventTimer {
public:
    CudaEventTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~CudaEventTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
    float stopMs(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, s));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_{nullptr};
    cudaEvent_t stop_{nullptr};
};

}  // namespace bench