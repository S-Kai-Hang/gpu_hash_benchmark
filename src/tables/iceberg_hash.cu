#include "tables/iceberg_hash.cuh"
#include <cmath>
#include "common/cuda_utils.cuh"

namespace bench {

namespace {

__global__ void pack_iht_pairs_kernel(const KeyT* __restrict__ keys,
                                      const ValueT* __restrict__ vals,
                                      bght::pair<KeyT, ValueT>* __restrict__ out,
                                      size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = bght::pair<KeyT, ValueT>{keys[i], vals[i]};
}

}  // namespace

void IcebergHashTable::allocate(size_t num_keys, double load_factor, uint32_t /*seed*/) {
    capacity_ = static_cast<size_t>(std::ceil(static_cast<double>(num_keys) / load_factor));
    table_ = std::make_unique<TableT>(capacity_, kEmptyKey, kEmptyVal);
}

bool IcebergHashTable::build(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) {
    bght::pair<KeyT, ValueT>* d_pairs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pairs, n * sizeof(bght::pair<KeyT, ValueT>)));
    uint32_t grid = static_cast<uint32_t>((n + 255) / 256);
    pack_iht_pairs_kernel<<<grid, 256, 0, stream>>>(d_keys, d_vals, d_pairs, n);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    bool ok = false;
    {
        NvtxRange r("bench_kernel");
        ok = table_->insert(d_pairs, d_pairs + n, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaFree(d_pairs));
    return ok;
}

void IcebergHashTable::lookup(const KeyT* d_queries, ValueT* d_results, size_t n, cudaStream_t stream) {
    NvtxRange r("bench_kernel");
    table_->find(d_queries, d_queries + n, d_results, stream);
}

bool IcebergHashTable::update(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) {
    // IHT natively supports concurrent/duplicate key insertion attempts
    bght::pair<KeyT, ValueT>* d_pairs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pairs, n * sizeof(bght::pair<KeyT, ValueT>)));
    uint32_t grid = static_cast<uint32_t>((n + 255) / 256);
    pack_iht_pairs_kernel<<<grid, 256, 0, stream>>>(d_keys, d_vals, d_pairs, n);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    bool ok = false;
    {
        NvtxRange r("bench_kernel");
        ok = table_->insert(d_pairs, d_pairs + n, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaFree(d_pairs));
    return ok;
}

void IcebergHashTable::clear() {
    table_.reset();
}

std::unique_ptr<IHashTable> make_iceberg_hash() {
    return std::make_unique<IcebergHashTable>();
}

}  // namespace bench