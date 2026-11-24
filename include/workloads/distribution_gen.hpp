#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include "workloads/workload_batch.cuh"

namespace bench {

struct HostWorkload {
    std::vector<KeyT> build_keys;
    std::vector<ValueT> build_vals;
    std::vector<KeyT> op_keys;
    std::vector<ValueT> op_vals;
};

// Exact inverse-CDF Zipfian generator valid for all alpha >= 0.0 (including alpha == 1.0)
class ZipfianGenerator {
public:
    ZipfianGenerator(size_t domain_size, double alpha, uint32_t seed);
    uint32_t sample();
    std::vector<uint32_t> sample_batch(size_t count);

private:
    size_t n_;
    double alpha_;
    uint64_t rng_state_;
    std::vector<double> cdf_;

    double next_uniform();
};

HostWorkload generate_workload(const WorkloadConfig& cfg);

}  // namespace bench