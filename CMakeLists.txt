cmake_minimum_required(VERSION 3.24)
project(gpu_hash_skew_bench LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 89)

# External dependencies (cloned into external/)
set(build_tests OFF CACHE BOOL "" FORCE)
set(build_benchmarks OFF CACHE BOOL "" FORCE)
add_subdirectory(external/BGHT)
add_subdirectory(external/SlabHash)

add_library(nvtx3 INTERFACE)
target_include_directories(nvtx3 INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/external/NVTX/c/include)

add_library(bench_core STATIC
    src/workloads/distribution_gen.cu
    src/tables/bucketed_cuckoo.cu
    src/tables/iceberg_hash.cu
    src/tables/slab_hash.cu
)

target_include_directories(bench_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(bench_core PUBLIC bght slabhash nvtx3)

target_compile_options(bench_core PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr --extended-lambda>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

add_executable(hash_bench src/main_bench.cu)
target_link_libraries(hash_bench PRIVATE bench_core)

# Tests
enable_testing()
add_executable(test_correctness tests/test_correctness.cu)
target_link_libraries(test_correctness PRIVATE bench_core)
add_test(NAME correctness COMMAND test_correctness)

add_executable(test_distributions tests/test_distributions.cpp)
target_link_libraries(test_distributions PRIVATE bench_core)
add_test(NAME distributions COMMAND test_distributions)

add_executable(test_skew_edge_cases tests/test_skew_edge_cases.cu)
target_link_libraries(test_skew_edge_cases PRIVATE bench_core)
add_test(NAME skew_edge_cases COMMAND test_skew_edge_cases)