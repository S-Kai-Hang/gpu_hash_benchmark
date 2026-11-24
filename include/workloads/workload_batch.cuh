#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include "common/cuda_utils.cuh"
#include "common/hash_table_interface.cuh"

namespace bench {

enum class OpKind { Lookup, Update, BuildOnly };
enum class KeyOrder { Random, Clustered };

struct WorkloadConfig {
    size_t num_build_keys = 1u << 22;
    size_t num_ops = 1u << 22;
    double load_factor = 0.85;
    double zipf_alpha = 0.99;
    double hit_rate = 1.0;
    OpKind op = OpKind::Lookup;
    KeyOrder order = KeyOrder::Random;
    bool cold_cache = true;
    uint32_t seed = 42;
};

struct DeviceWorkloadBatch {
    KeyT* d_build_keys = nullptr;
    ValueT* d_build_vals = nullptr;
    KeyT* d_op_keys = nullptr;
    ValueT* d_op_vals = nullptr;
    ValueT* d_results = nullptr;
    size_t num_build = 0;
    size_t num_ops = 0;

    void allocate(size_t n_build, size_t n_ops) {
        free_all();
        num_build = n_build;
        num_ops = n_ops;
        CUDA_CHECK(cudaMalloc(&d_build_keys, n_build * sizeof(KeyT)));
        CUDA_CHECK(cudaMalloc(&d_build_vals, n_build * sizeof(ValueT)));
        CUDA_CHECK(cudaMalloc(&d_op_keys, n_ops * sizeof(KeyT)));
        CUDA_CHECK(cudaMalloc(&d_op_vals, n_ops * sizeof(ValueT)));
        CUDA_CHECK(cudaMalloc(&d_results, n_ops * sizeof(ValueT)));
    }

    void upload(const std::vector<KeyT>& h_build_k,
                const std::vector<ValueT>& h_build_v,
                const std::vector<KeyT>& h_op_k,
                const std::vector<ValueT>& h_op_v) {
        allocate(h_build_k.size(), h_op_k.size());
        CUDA_CHECK(cudaMemcpy(d_build_keys, h_build_k.data(), num_build * sizeof(KeyT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_build_vals, h_build_v.data(), num_build * sizeof(ValueT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_op_keys, h_op_k.data(), num_ops * sizeof(KeyT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_op_vals, h_op_v.data(), num_ops * sizeof(ValueT), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_results, 0xFF, num_ops * sizeof(ValueT)));
    }

    void free_all() {
        if (d_build_keys) cudaFree(d_build_keys);
        if (d_build_vals) cudaFree(d_build_vals);
        if (d_op_keys) cudaFree(d_op_keys);
        if (d_op_vals) cudaFree(d_op_vals);
        if (d_results) cudaFree(d_results);
        d_build_keys = d_op_keys = nullptr;
        d_build_vals = d_op_vals = d_results = nullptr;
    }

    ~DeviceWorkloadBatch() { free_all(); }
};

}  // namespace bench