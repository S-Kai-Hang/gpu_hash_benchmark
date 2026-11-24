#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace bench {

using KeyT = uint32_t;
using ValueT = uint32_t;

constexpr KeyT kEmptyKey = std::numeric_limits<KeyT>::max();
constexpr ValueT kEmptyVal = std::numeric_limits<ValueT>::max();

class IHashTable {
public:
    virtual ~IHashTable() = default;

    virtual std::string name() const = 0;
    virtual void allocate(size_t num_keys, double load_factor, uint32_t seed) = 0;

    // Bulk build of unique keys; returns false if insertion/eviction fails
    virtual bool build(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) = 0;

    // Bulk lookup; writes kEmptyVal if not found
    virtual void lookup(const KeyT* d_queries, ValueT* d_results, size_t n, cudaStream_t stream) = 0;

    // Bulk update/upsert for skew write-contention studies
    virtual bool update(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) = 0;

    virtual void clear() = 0;
};

std::unique_ptr<IHashTable> make_bucketed_cuckoo();
std::unique_ptr<IHashTable> make_iceberg_hash();
std::unique_ptr<IHashTable> make_slab_hash();

}  // namespace bench