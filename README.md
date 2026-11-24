\# GPU Hash Skew Benchmark (Ada Lovelace / SM 8.9)



Benchmarks the impact of variable Zipfian key-skew distributions on warp divergence,

L2 cache/atomic behavior, and hardware execution efficiency across:

\- \*\*Bucketed Cuckoo Hashing\*\* (`owensgroup/BGHT` `bght::bcht`)

\- \*\*Iceberg Hashing\*\* (`owensgroup/BGHT` `bght::iht`)

\- \*\*Slab Hashing\*\* (`owensgroup/SlabHash`)



\## Quick Start



```bash

\# 1. Clone external dependencies

mkdir -p external

git clone \[https://github.com/owensgroup/BGHT.git](https://github.com/owensgroup/BGHT.git) external/BGHT

git clone --branch release-v3 --depth 1 \[https://github.com/NVIDIA/NVTX.git](https://github.com/NVIDIA/NVTX.git) external/NVTX

git clone --recursive \[https://github.com/owensgroup/SlabHash.git](https://github.com/owensgroup/SlabHash.git) external/SlabHash

\# Apply modified external/SlabHash/{CMakeLists.txt, src/gpu\_hash\_table.cuh}



\# 2. Build for Ada Lovelace (sm\_89) with -lineinfo

cmake -B build -DCMAKE\_BUILD\_TYPE=Release

cmake --build build -j

ctest --test-dir build --output-on-failure



\# 3. Lock GPU clocks and run sweeps

sudo bash scripts/env\_setup.sh

python3 scripts/run\_throughput\_sweep.py --config configs/sweep\_matrix.yaml

python3 scripts/run\_ncu\_profile.py --config configs/sweep\_matrix.yaml --metrics configs/ncu\_metrics.txt

python3 scripts/parse\_ncu\_reports.py --input results/ncu\_reports --output results/processed/ncu\_summary.parquet

