#pragma once

#include <cstdint>

namespace bench {

struct Murmur3Hash32 {
    using result_type = uint32_t;
    using argument_type = uint32_t;

    uint32_t seed;

    __host__ __device__ explicit constexpr Murmur3Hash32(uint32_t s = 0x9e3779b9u) : seed(s) {}

    __host__ __device__ __forceinline__ uint32_t operator()(uint32_t key) const noexcept {
        uint32_t h = key ^ seed;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
        return h;
    }
};

// Independent seeded instantiations for multi-hash schemes (Cuckoo / Iceberg)
template <uint32_t Seed>
struct StaticMurmur3Hash32 {
    using key_type = uint32_t;
    using result_type = uint32_t;
    using argument_type = uint32_t;

    __host__ __device__ __forceinline__ uint32_t operator()(uint32_t key) const noexcept {
        return Murmur3Hash32(Seed)(key);
    }
};

using HashFn0 = StaticMurmur3Hash32<0x9e3779b9u>;
using HashFn1 = StaticMurmur3Hash32<0x85ebca6bu>;
using HashFn2 = StaticMurmur3Hash32<0xc2b2ae35u>;
using HashFn3 = StaticMurmur3Hash32<0x27d4eb2fu>;

}  // namespace bench