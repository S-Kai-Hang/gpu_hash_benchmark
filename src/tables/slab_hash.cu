#include "tables/slab_hash.cuh"
#include <cmath>
#include "common/cuda_utils.cuh"

namespace bench {

namespace {

// Translate SlabHash's SEARCH_NOT_FOUND sentinel into unified kEmptyVal
__global__ void normalize_slab_results(ValueT* __restrict__ res, size_t n) {
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n && res[i] == SEARCH_NOT_FOUND) {
        res[i] = kEmptyVal;
    }
}

}  // namespace

void SlabHashTable::allocate(size_t num_keys, double load_factor, uint32_t seed) {
    // Each 128B concurrent-map slab holds 15 key-value pairs (30 lanes data + 1 next ptr + 1 empty)
    constexpr double kSlotsPerSlab = 15.0;
    uint32_t num_buckets = static_cast<uint32_t>(
        std::ceil(static_cast<double>(num_keys) / (kSlotsPerSlab * load_factor)));
    if (num_buckets < 1u) num_buckets = 1u;

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    table_ = std::make_unique<AdapterT>(
        static_cast<uint32_t>(num_keys), num_buckets, static_cast<uint32_t>(dev), seed, HashFn0{});
}

bool SlabHashTable::build(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) {
    NvtxRange r("bench_kernel");
    table_->buildBulk(d_keys, d_vals, static_cast<uint32_t>(n), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

void SlabHashTable::lookup(const KeyT* d_queries, ValueT* d_results, size_t n, cudaStream_t stream) {
    {
        NvtxRange r("bench_kernel");
        table_->searchBulk(d_queries, d_results, static_cast<uint32_t>(n), stream);
    }
    uint32_t grid = static_cast<uint32_t>((n + 255) / 256);
    normalize_slab_results<<<grid, 256, 0, stream>>>(d_results, n);
}

bool SlabHashTable::update(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) {
    NvtxRange r("bench_kernel");
    table_->updateBulk(d_keys, d_vals, static_cast<uint32_t>(n), stream);
    return true;
}

void SlabHashTable::clear() {
    table_.reset();
}

std::unique_ptr<IHashTable> make_slab_hash() {
    return std::make_unique<SlabHashTable>();
}

}  // namespace bench