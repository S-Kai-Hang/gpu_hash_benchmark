#include "workloads/distribution_gen.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace bench {

namespace {

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

ZipfianGenerator::ZipfianGenerator(size_t domain_size, double alpha, uint32_t seed)
    : n_(domain_size), alpha_(alpha), rng_state_(static_cast<uint64_t>(seed) + 1ULL) {
    if (n_ == 0) throw std::invalid_argument("Zipfian domain_size must be > 0");
    if (alpha_ < 0.0) throw std::invalid_argument("Zipfian alpha must be >= 0");

    if (alpha_ > 0.0) {
        cdf_.resize(n_);
        double sum = 0.0;
        for (size_t i = 0; i < n_; ++i) {
            sum += 1.0 / std::pow(static_cast<double>(i + 1), alpha_);
            cdf_[i] = sum;
        }
        const double inv_sum = 1.0 / sum;
        for (double& v : cdf_) v *= inv_sum;
        cdf_.back() = 1.0;
    }
}

double ZipfianGenerator::next_uniform() {
    uint64_t r = splitmix64(rng_state_);
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
}

uint32_t ZipfianGenerator::sample() {
    if (alpha_ == 0.0) {
        return static_cast<uint32_t>(splitmix64(rng_state_) % n_);
    }
    double u = next_uniform();
    auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
    size_t rank = static_cast<size_t>(std::distance(cdf_.begin(), it));
    return static_cast<uint32_t>(rank < n_ ? rank : n_ - 1);
}

std::vector<uint32_t> ZipfianGenerator::sample_batch(size_t count) {
    std::vector<uint32_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = sample();
    }
    return out;
}

HostWorkload generate_workload(const WorkloadConfig& cfg) {
    HostWorkload wl;
    wl.build_keys.resize(cfg.num_build_keys);
    wl.build_vals.resize(cfg.num_build_keys);
    wl.op_keys.resize(cfg.num_ops);
    wl.op_vals.resize(cfg.num_ops);

    std::mt19937_64 rng(cfg.seed);

    // 1. Construct unique non-sentinel build keys (space [1, 2*N] shuffled)
    std::vector<KeyT> universe(cfg.num_build_keys * 2);
    std::iota(universe.begin(), universe.end(), 1u);
    std::shuffle(universe.begin(), universe.end(), rng);

    for (size_t i = 0; i < cfg.num_build_keys; ++i) {
        wl.build_keys[i] = universe[i];
        wl.build_vals[i] = universe[i] ^ 0xA5A55A5Au;
    }

    // Separate disjoint negative-key pool for controlled hit_rate
    const KeyT* neg_pool = universe.data() + cfg.num_build_keys;

    // 2. Map Zipfian ranks to randomly permuted build/negative keys
    ZipfianGenerator zipf(cfg.num_build_keys, cfg.zipf_alpha, cfg.seed + 17u);
    std::uniform_real_distribution<double> coin(0.0, 1.0);

    for (size_t i = 0; i < cfg.num_ops; ++i) {
        uint32_t rank = zipf.sample();
        bool is_hit = (cfg.hit_rate >= 1.0) || (cfg.hit_rate > 0.0 && coin(rng) < cfg.hit_rate);
        KeyT k = is_hit ? wl.build_keys[rank] : neg_pool[rank];
        wl.op_keys[i] = k;
        wl.op_vals[i] = static_cast<ValueT>(i + 1u);
    }

    // 3. Optional warp-clustered ordering (sort windows of 1024 ops to induce spatial coherence)
    if (cfg.order == KeyOrder::Clustered) {
        constexpr size_t kWindow = 1024;
        for (size_t start = 0; start < wl.op_keys.size(); start += kWindow) {
            size_t end = std::min(start + kWindow, wl.op_keys.size());
            std::sort(wl.op_keys.begin() + start, wl.op_keys.begin() + end);
        }
    }

    return wl;
}

}  // namespace bench