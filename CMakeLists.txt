cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler")
endif()

set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target CUDA architecture (RTX 3070 sm_86)")

project(g4x LANGUAGES C CXX ASM CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(g4x_core STATIC
  src/loader/fitq_loader.cpp
  src/cpu_asm/fitq_zen3.S
  src/cpu_asm/cpu_kernels.cpp
  src/gpu_ptx/fitq_sm86.cu
)

target_include_directories(g4x_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(g4x_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver3 -mtune=znver3 -mavx2 -mfma -mbmi2 -mf16c -fno-exceptions -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --ptxas-options=-v -Xcompiler=-O3,-march=znver3,-fno-exceptions>
)

target_link_libraries(g4x_core PUBLIC
  CUDA::cudart
  Threads::Threads
)

set_target_properties(g4x_core PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(test_fitq_ref tests/test_fitq_ref.cpp)
target_compile_options(test_fitq_ref PRIVATE -O3 -march=znver3 -mtune=znver3 -fno-exceptions -Wall -Wextra)
target_link_libraries(test_fitq_ref PRIVATE g4x_core)

add_executable(bench_roofline tests/bench_roofline.cpp)
target_compile_options(bench_roofline PRIVATE -O3 -march=znver3 -mtune=znver3 -fno-exceptions -Wall -Wextra)
target_link_libraries(bench_roofline PRIVATE g4x_core)

add_library(g4x_runtime STATIC
  src/loader/gguf_min.cpp
  src/loader/g4x_q4_pack.cpp
  src/loader/g4x_cold_q2.cpp
  src/gpu_ptx/gemma4_ops.cu
  src/gpu_ptx/mtp_kernels.cu
  src/gpu_ptx/dflash_kernels.cu
  src/gpu_ptx/eagle3_kernels.cu
  src/gpu_ptx/vision_kernels.cu
  src/gpu_ptx/turboquant_kv.cu
  src/vision/gemma4_vision.cpp
  src/runtime/tokenizer.cpp
  src/runtime/gemma4_engine.cpp
  src/runtime/mtp_drafter.cpp
  src/runtime/dflash_drafter.cpp
  src/runtime/eagle3_drafter.cpp
)
target_compile_options(g4x_runtime PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=znver3 -mtune=znver3 -mavx2 -mfma -mbmi2 -mf16c -fno-exceptions -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --ptxas-options=-v -Xcompiler=-O3,-march=znver3,-fno-exceptions>
)
target_link_libraries(g4x_runtime PUBLIC g4x_core png16 jpeg)
set_target_properties(g4x_runtime PROPERTIES CUDA_ARCHITECTURES 86)

add_executable(g4x-cli src/runtime/main_cli.cpp)
target_compile_options(g4x-cli PRIVATE -O3 -march=znver3 -mtune=znver3 -fno-exceptions -Wall -Wextra)
target_link_libraries(g4x-cli PRIVATE g4x_runtime)

add_executable(g4x-serve src/runtime/server.cpp)
target_compile_options(g4x-serve PRIVATE -O3 -march=znver3 -mtune=znver3 -fno-exceptions -Wall -Wextra)
target_link_libraries(g4x-serve PRIVATE g4x_runtime)

add_executable(g4x-bench tests/bench_e2e.cpp)
target_compile_options(g4x-bench PRIVATE -O3 -march=znver3 -mtune=znver3 -fno-exceptions -Wall -Wextra)
target_link_libraries(g4x-bench PRIVATE g4x_runtime)
