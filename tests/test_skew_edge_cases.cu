#include <cassert>
#include <iostream>
#include <vector>
#include "common/cuda_utils.cuh"
#include "common/hash_table_interface.cuh"
#include "workloads/distribution_gen.hpp"
#include "workloads/workload_batch.cuh"

using namespace bench;

int main() {
    // Stress test: extreme alpha=1.8 update storm where top-10 keys dominate all warps
    WorkloadConfig cfg;
    cfg.num_build_keys = 1u << 15;
    cfg.num_ops = 1u << 16;
    cfg.load_factor = 0.85;
    cfg.zipf_alpha = 1.8;
    cfg.hit_rate = 1.0;
    cfg.op = OpKind::Update;
    cfg.seed = 999;

    HostWorkload wl = generate_workload(cfg);
    DeviceWorkloadBatch dev;
    dev.upload(wl.build_keys, wl.build_vals, wl.op_keys, wl.op_vals);

    for (auto& tbl : {make_bucketed_cuckoo(), make_iceberg_hash(), make_slab_hash()}) {
        tbl->allocate(cfg.num_build_keys, cfg.load_factor, cfg.seed);
        bool build_ok = tbl->build(dev.d_build_keys, dev.d_build_vals, dev.num_build, 0);
        assert(build_ok && "High load-factor build failed");

        bool upd_ok = tbl->update(dev.d_op_keys, dev.d_op_vals, dev.num_ops, 0);
        assert(upd_ok && "Skew update storm failed");

        // Post-storm lookup must execute cleanly without illegal memory access or hang
        tbl->lookup(dev.d_op_keys, dev.d_results, dev.num_ops, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "[PASS] Extreme skew edge-case storm: " << tbl->name() << "\n";
    }
    return 0;
}