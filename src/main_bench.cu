#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include "common/cuda_utils.cuh"
#include "common/hash_table_interface.cuh"
#include "workloads/distribution_gen.hpp"
#include "workloads/workload_batch.cuh"

using namespace bench;

namespace {

std::unique_ptr<IHashTable> create_table(const std::string& name) {
    if (name == "bcht") return make_bucketed_cuckoo();
    if (name == "iht") return make_iceberg_hash();
    if (name == "slab") return make_slab_hash();
    std::cerr << "Unknown table: " << name << "\n";
    std::exit(EXIT_FAILURE);
}

void print_usage() {
    std::cerr << "Usage: hash_bench --table [bcht|iht|slab] --op [lookup|update|build] "
              << "--n_build N --n_ops M --lf 0.85 --alpha 0.99 --hit_rate 1.0 "
              << "--order [random|clustered] --cache [cold|warm] --seed 42 "
              << "--warmup 3 --iters 10 [--profile_single]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string table_name = "bcht";
    WorkloadConfig cfg;
    int warmup = 3;
    int iters = 10;
    bool profile_single = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { print_usage(); std::exit(EXIT_FAILURE); }
            return argv[++i];
        };
        if (arg == "--table") table_name = next();
        else if (arg == "--op") {
            std::string op = next();
            if (op == "lookup") cfg.op = OpKind::Lookup;
            else if (op == "update") cfg.op = OpKind::Update;
            else if (op == "build") cfg.op = OpKind::BuildOnly;
        }
        else if (arg == "--n_build") cfg.num_build_keys = std::stoull(next());
        else if (arg == "--n_ops") cfg.num_ops = std::stoull(next());
        else if (arg == "--lf") cfg.load_factor = std::stod(next());
        else if (arg == "--alpha") cfg.zipf_alpha = std::stod(next());
        else if (arg == "--hit_rate") cfg.hit_rate = std::stod(next());
        else if (arg == "--order") cfg.order = (next() == "clustered") ? KeyOrder::Clustered : KeyOrder::Random;
        else if (arg == "--cache") cfg.cold_cache = (next() == "cold");
        else if (arg == "--seed") cfg.seed = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--warmup") warmup = std::stoi(next());
        else if (arg == "--iters") iters = std::stoi(next());
        else if (arg == "--profile_single") profile_single = true;
    }

    if (profile_single) {
        warmup = 0;
        iters = 1;
    }

    HostWorkload host_wl = generate_workload(cfg);
    DeviceWorkloadBatch dev_wl;
    dev_wl.upload(host_wl.build_keys, host_wl.build_vals, host_wl.op_keys, host_wl.op_vals);

    L2CacheFlusher flusher(0);
    CudaEventTimer timer;
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto table = create_table(table_name);
    table->allocate(cfg.num_build_keys, cfg.load_factor, cfg.seed);

    bool build_ok = true;
    if (cfg.op != OpKind::BuildOnly) {
        build_ok = table->build(dev_wl.d_build_keys, dev_wl.d_build_vals, dev_wl.num_build, stream);
        if (!build_ok) {
            std::printf("{\"table\":\"%s\",\"build_ok\":false}\n", table_name.c_str());
            return 0;
        }
    }

    // Warmup iterations (outside NVTX measurement when not profiling)
    for (int w = 0; w < warmup; ++w) {
        if (cfg.op == OpKind::Lookup) {
            table->lookup(dev_wl.d_op_keys, dev_wl.d_results, dev_wl.num_ops, stream);
        } else if (cfg.op == OpKind::Update) {
            table->update(dev_wl.d_op_keys, dev_wl.d_op_vals, dev_wl.num_ops, stream);
        } else {
            table->allocate(cfg.num_build_keys, cfg.load_factor, cfg.seed);
            table->build(dev_wl.d_build_keys, dev_wl.d_build_vals, dev_wl.num_build, stream);
        }
    }

    std::vector<double> times_ms;
    times_ms.reserve(iters);

    for (int it = 0; it < iters; ++it) {
        if (cfg.cold_cache) {
            flusher.flush(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        if (cfg.op == OpKind::BuildOnly) {
            table->allocate(cfg.num_build_keys, cfg.load_factor, cfg.seed);
        }

        timer.start(stream);
        if (cfg.op == OpKind::Lookup) {
            table->lookup(dev_wl.d_op_keys, dev_wl.d_results, dev_wl.num_ops, stream);
        } else if (cfg.op == OpKind::Update) {
            table->update(dev_wl.d_op_keys, dev_wl.d_op_vals, dev_wl.num_ops, stream);
        } else {
            build_ok = table->build(dev_wl.d_build_keys, dev_wl.d_build_vals, dev_wl.num_build, stream);
        }
        double elapsed_ms = static_cast<double>(timer.stopMs(stream));
        times_ms.push_back(elapsed_ms);
    }

    std::sort(times_ms.begin(), times_ms.end());
    double median_ms = times_ms[times_ms.size() / 2];
    size_t ops = (cfg.op == OpKind::BuildOnly) ? cfg.num_build_keys : cfg.num_ops;
    double mops = (static_cast<double>(ops) / (median_ms * 1e-3)) / 1e6;

    std::printf(
        "{\"table\":\"%s\",\"op\":\"%s\",\"n_build\":%zu,\"n_ops\":%zu,"
        "\"lf\":%.2f,\"alpha\":%.2f,\"hit_rate\":%.2f,\"order\":\"%s\","
        "\"cache\":\"%s\",\"seed\":%u,\"build_ok\":%s,\"median_ms\":%.4f,\"mops\":%.3f}\n",
        table_name.c_str(),
        cfg.op == OpKind::Lookup ? "lookup" : (cfg.op == OpKind::Update ? "update" : "build"),
        cfg.num_build_keys, cfg.num_ops, cfg.load_factor, cfg.zipf_alpha, cfg.hit_rate,
        cfg.order == KeyOrder::Clustered ? "clustered" : "random",
        cfg.cold_cache ? "cold" : "warm",
        cfg.seed, build_ok ? "true" : "false", median_ms, mops);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}