#pragma once

#include <bght/bcht.hpp>
#include <memory>
#include "common/hash_functions.cuh"
#include "common/hash_table_interface.cuh"

namespace bench {

class BucketedCuckooTable final : public IHashTable {
public:
    using TableT = bght::bcht<KeyT, ValueT, bght::MurmurHash3_32<KeyT>>;

    std::string name() const override { return "bcht"; }
    void allocate(size_t num_keys, double load_factor, uint32_t seed) override;
    bool build(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) override;
    void lookup(const KeyT* d_queries, ValueT* d_results, size_t n, cudaStream_t stream) override;
    bool update(const KeyT* d_keys, const ValueT* d_vals, size_t n, cudaStream_t stream) override;
    void clear() override;

private:
    std::unique_ptr<TableT> table_;
    size_t capacity_{0};
};

}  // namespace bench