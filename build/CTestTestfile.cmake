# CMake generated Testfile for 
# Source directory: /mnt/c/Users/seowk/Downloads/parallel_project
# Build directory: /mnt/c/Users/seowk/Downloads/parallel_project/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test([=[correctness]=] "/mnt/c/Users/seowk/Downloads/parallel_project/build/test_correctness")
set_tests_properties([=[correctness]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;44;add_test;/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;0;")
add_test([=[distributions]=] "/mnt/c/Users/seowk/Downloads/parallel_project/build/test_distributions")
set_tests_properties([=[distributions]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;48;add_test;/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;0;")
add_test([=[skew_edge_cases]=] "/mnt/c/Users/seowk/Downloads/parallel_project/build/test_skew_edge_cases")
set_tests_properties([=[skew_edge_cases]=] PROPERTIES  _BACKTRACE_TRIPLES "/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;52;add_test;/mnt/c/Users/seowk/Downloads/parallel_project/CMakeLists.txt;0;")
subdirs("external/BGHT")
subdirs("external/SlabHash")
