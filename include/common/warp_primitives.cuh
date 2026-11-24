#pragma once

#include <cooperative_groups.h>
#include <cstdint>

namespace bench {

constexpr uint32_t kFullWarpMask = 0xFFFFFFFFu;
constexpr uint32_t kWarpSize = 32u;

__device__ __forceinline__ uint32_t lane_id() noexcept {
    return threadIdx.x & 31u;
}

__device__ __forceinline__ uint32_t warp_ballot(bool pred, uint32_t mask = kFullWarpMask) noexcept {
    return __ballot_sync(mask, pred);
}

__device__ __forceinline__ uint32_t warp_match_any(uint32_t val, uint32_t mask = kFullWarpMask) noexcept {
    return __match_any_sync(mask, val);
}

template <typename T>
__device__ __forceinline__ T warp_shfl(T val, int src_lane, uint32_t mask = kFullWarpMask) noexcept {
    return __shfl_sync(mask, val, src_lane);
}

__device__ __forceinline__ uint32_t active_lane_count() noexcept {
    return __popc(__activemask());
}

}  // namespace bench