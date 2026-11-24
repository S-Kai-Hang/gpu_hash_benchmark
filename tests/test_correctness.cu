#include <cassert>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <vector>
#include "common/cuda_utils.cuh"
#include "common/hash_table_interface.cuh"
#include "workloads/distribution_gen.hpp"
#include "workloads/workload_batch.cuh"

using namespace bench;

static void verify_table(std::unique_ptr<IHashTable> table, double alpha) {
    WorkloadConfig cfg;
    cfg.num_build_keys = 1u << 16;
    cfg.num_ops = 1u << 16;
    cfg.load_factor = 0.70;
    cfg.zipf_alpha = alpha;
    cfg.hit_rate = 0.50;
    cfg.seed = 123;

    HostWorkload wl = generate_workload(cfg);
    DeviceWorkloadBatch dev;
    dev.upload(wl.build_keys, wl.build_vals, wl.op_keys, wl.op_vals);

    std::unordered_map<KeyT, ValueT> ref;
    ref.reserve(wl.build_keys.size());
    for (size_t i = 0; i < wl.build_keys.size(); ++i) {
        ref[wl.build_keys[i]] = wl.build_vals[i];
    }

    table->allocate(cfg.num_build_keys, cfg.load_factor, cfg.seed);
    bool ok = table->build(dev.d_build_keys, dev.d_build_vals, dev.num_build, 0);
    assert(ok && "Build failed during correctness test");

    table->lookup(dev.d_op_keys, dev.d_results, dev.num_ops, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<ValueT> h_res(dev.num_ops);
    CUDA_CHECK(cudaMemcpy(h_res.data(), dev.d_results, dev.num_ops * sizeof(ValueT), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < wl.op_keys.size(); ++i) {
        auto it = ref.find(wl.op_keys[i]);
        ValueT expected = (it == ref.end()) ? kEmptyVal : it->second;
        if (h_res[i] != expected) {
            std::cerr << "[" << table->name() << "] Mismatch at idx=" << i
                      << " key=" << wl.op_keys[i] << " got=" << h_res[i]
                      << " expected=" << expected << "\n";
            std::exit(EXIT_FAILURE);
        }
    }
    std::cout << "[PASS] " << table->name() << " alpha=" << alpha << "\n";
}

int main() {
    for (double alpha : {0.0, 0.99, 1.5}) {
        verify_table(make_bucketed_cuckoo(), alpha);
        verify_table(make_iceberg_hash(), alpha);
        verify_table(make_slab_hash(), alpha);
    }
    return 0;
}