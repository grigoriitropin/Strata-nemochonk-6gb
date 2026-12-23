# engine/src/nemochonk/CMakeLists.txt - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B).
# No third-party tensor-library dependency. Reuses Strata native sk_codecs.cpp + safetensors_lite.hpp + dp4a.hpp.
# Supports CUDA 11.8 / 12.x / 13.x across Turing (sm_75), Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90), Blackwell (sm_100/120), plus Pascal (sm_61) on CUDA 11.8/12.x.
cmake_minimum_required(VERSION 3.24)

# Standalone vs parent Strata engine/CMakeLists.txt detection
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(_nc_standalone ON)
  project(strata_nemochonk LANGUAGES CXX)
else()
  set(_nc_standalone OFF)
endif()

# Shared engine version from engine/CMakeLists.txt (single source of truth)
set(NEMOCHONK_VERSION "" CACHE STRING "override engine version")
if(NOT NEMOCHONK_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_VERSION)
  set(NEMOCHONK_VERSION "0.1.83")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# AMD wave32 (RDNA3 gfx1100 and later): the .cu sources compile as HIP through engine/include/strata/hip_compat,
# which maps the CUDA runtime, cuBLAS and bfloat16 names onto HIP and hipBLAS.  Standalone builds only.
option(NEMOCHONK_HIP "Build strata-nemochonk for AMD GPUs through HIP (standalone build)" OFF)
if(NEMOCHONK_HIP AND NOT _nc_standalone)
  message(FATAL_ERROR "NEMOCHONK_HIP needs the standalone build: cmake -S engine/src/nemochonk -DNEMOCHONK_HIP=ON")
endif()

if(NEMOCHONK_HIP)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "AMD GPU targets")
  endif()
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  message(STATUS "strata-nemochonk: HIP ${hip_VERSION} targets = ${CMAKE_HIP_ARCHITECTURES}")
else()
  # Both entry points must check for overrides before CMake caches nvcc's default.
  set(_nc_auto_archs OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(_nc_auto_archs ON)
  endif()
  enable_language(CUDA)
  if(_nc_auto_archs)
    set(_nc_archs 75 80 86)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
      list(APPEND _nc_archs 89)
    endif()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
      list(APPEND _nc_archs 90)
    endif()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
      list(APPEND _nc_archs 120a)
    endif()
    # Persist the complete list so reconfiguring the same tree keeps the same targets.
    set(CMAKE_CUDA_ARCHITECTURES "${_nc_archs}" CACHE STRING "CUDA SM architectures" FORCE)
  endif()
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "strata-nemochonk: CUDA ${CMAKE_CUDA_COMPILER_VERSION} architectures = ${CMAKE_CUDA_ARCHITECTURES}")
endif()
find_package(Threads REQUIRED)

get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()

set(_nc_core_srcs
  nc_cpu_mxfp4.cpp
  nc_kernels.cu
  nc_kquant_kernels.cu
  nc_engine.cu
)
if(_nc_is_x86)
  # Isolate AVX2+FMA+F16C strictly to runtime-dispatched x86 TUs (never compile baseline TUs or sk_codecs.cpp unconditionally with AVX2)
  list(APPEND _nc_core_srcs
    nc_cpu_mxfp4_avx2.cpp
    nc_sk_dispatch.cpp
    ${_engine_root}/src/quant/sk_codecs_base.cpp
    ${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp
  )
else()
  list(APPEND _nc_core_srcs ${_engine_root}/src/quant/sk_codecs.cpp)
endif()

add_library(nemochonk_core STATIC ${_nc_core_srcs})
target_include_directories(nemochonk_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${_engine_root}/include
  ${_engine_root}
  PRIVATE
  ${_engine_root}/src/quant
)
if(NEMOCHONK_HIP)
  set(_nc_hip_compat "${_engine_root}/include/strata/hip_compat")
  set_source_files_properties(nc_kernels.cu nc_kquant_kernels.cu nc_engine.cu nc_main.cpp nc_unit_test.cpp PROPERTIES LANGUAGE HIP)
  target_include_directories(nemochonk_core BEFORE PUBLIC "${_nc_hip_compat}")
  target_compile_definitions(nemochonk_core PUBLIC STRATA_USE_HIP=1)
  # The shim renames the CUDA runtime to HIP; force-include it into every host and device source, as the main engine does.
  target_compile_options(nemochonk_core PUBLIC
    "$<$<COMPILE_LANGUAGE:CXX,HIP>:SHELL:-include ${_nc_hip_compat}/cuda_runtime.h>")
  target_link_libraries(nemochonk_core PUBLIC hip::host roc::hipblas Threads::Threads)
else()
  target_link_libraries(nemochonk_core PUBLIC
    CUDA::cudart
    CUDA::cublas
    Threads::Threads
  )
endif()

# Per-TU SIMD flags: baseline ISA on nc_cpu_mxfp4.cpp, nc_sk_dispatch.cpp, sk_codecs_base.cpp; AVX2+FMA+F16C isolated in AVX2 TUs only
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1)
  set_source_files_properties(nc_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
                              COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
endif()

option(NEMOCHONK_PTXAS_VERBOSE "Pass --ptxas-options=-v to nvcc to inspect register usage and spills" OFF)
set(_nc_cuda_extra_flags "")
if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(61)([-;]|$)")
  list(APPEND _nc_cuda_extra_flags -Wno-deprecated-gpu-targets)
endif()
target_compile_options(nemochonk_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr ${_nc_cuda_extra_flags}>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${NEMOCHONK_PTXAS_VERBOSE}>>:--ptxas-options=-v>
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  # nvcc --use_fast_math minus its finite-math assumption (softmax masks use -inf): the fused Q8_1 epilogues are bit-exact
  # with the standalone quantizer only when x / 127.0f becomes x * (1 / 127.0f), as it does under nvcc.
  $<$<COMPILE_LANGUAGE:HIP>:-O3 -freciprocal-math -ffp-contract=fast -fno-math-errno -fgpu-flush-denormals-to-zero>
)


add_executable(strata-nemochonk nc_main.cpp)
target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-nemochonk)
endif()

add_executable(nc_unit_test nc_unit_test.cpp)
target_link_libraries(nc_unit_test PRIVATE nemochonk_core)
if(_nc_standalone)
  enable_testing()
endif()
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME nc_unit_test COMMAND nc_unit_test)
endif()

# ---- ncx: .strata v3.1 pack runtime (nc-cuda lane): PR kernels + codec-aware routed experts ----
enable_language(C)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(ncx_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncx_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)
add_executable(ncx ncx/ncx_main.cu ncx/ncx_peer.cu ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
target_include_directories(ncx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
target_link_libraries(ncx PRIVATE nemochonk_core ncx_zstd)
target_compile_options(ncx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_codeccheck COMMAND $<TARGET_FILE:ncx> codeccheck)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    set(_nc_tests "${_engine_root}/tests/nemochonk")
    add_test(NAME ncx_cli COMMAND "${Python3_EXECUTABLE}" "${_nc_tests}/check_ncx_cli.py" "$<TARGET_FILE:ncx>")
    set(NCX_TEST_MODEL "$ENV{NCX_TEST_MODEL}" CACHE FILEPATH "Optional .strata pack for model-dependent ncx tests")
    add_test(NAME ncx_super COMMAND "${Python3_EXECUTABLE}" "${_nc_tests}/check_ncx_super.py" "$<TARGET_FILE:ncx>" "${NCX_TEST_MODEL}")
    set_tests_properties(ncx_super PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
      add_test(NAME nc_cuda_config COMMAND "${Python3_EXECUTABLE}" "${_nc_tests}/check_cuda_config.py"
        "${CMAKE_COMMAND}" "${CMAKE_CTEST_COMMAND}" "${CMAKE_GENERATOR}" "${CMAKE_CUDA_COMPILER}" "${CMAKE_CUDA_COMPILER_VERSION}")
    endif()
  endif()
endif()
# `--version` prints the shared engine version (engine/CMakeLists.txt), as build.py and verify_pkg.py check
target_compile_definitions(ncx PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")
# NCX_FLEET_RPATH: the fleet tarball layout (CUDA libs in lib/ next to the binary, DT_RPATH $ORIGIN:$ORIGIN/lib).  Off for release packages:
# tools/packaging/nemochonk/build.py sets CMAKE_INSTALL_RPATH / CMAKE_BUILD_WITH_INSTALL_RPATH, so the program gets RUNPATH $ORIGIN only.
option(NCX_FLEET_RPATH "ncx: DT_RPATH $ORIGIN:$ORIGIN/lib for the fleet tarball layout (release packages leave it off)" ON)
if(UNIX AND NCX_FLEET_RPATH)
  target_link_options(ncx PRIVATE "LINKER:--disable-new-dtags" "LINKER:-rpath,$ORIGIN:$ORIGIN/lib")
endif()

# Deterministic DSA top-2048 selection differential test: runs the production selection kernels on
# synthetic score matrices against an exact CPU reference (no model load).
if(NOT NEMOCHONK_HIP)
  add_executable(ncx_dsa_topk_diff_test ncx/ncx_dsa_topk_diff_test.cu)
  target_include_directories(ncx_dsa_topk_diff_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ncx_dsa_topk_diff_test PRIVATE nemochonk_core)
  target_compile_options(ncx_dsa_topk_diff_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  if(_nc_standalone OR STRATA_BUILD_TESTS)
    add_test(NAME ncx_dsa_topk_diff_test COMMAND $<TARGET_FILE:ncx_dsa_topk_diff_test>)
    set_tests_properties(ncx_dsa_topk_diff_test PROPERTIES TIMEOUT 600)
  endif()
endif()

# ---- ncx CPU routed experts (nc-cuda lane): compute VRAM-pool misses in place on the CPU from RAM slabs ----
# Baseline TU (pool, scalar kernels, dispatch) + AVX2 / AVX-512 TUs with per-file flags, chosen at runtime.
set(_ncx_cpuexp_srcs ncx/ncx_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp ncx/ncx_cpu_expert_avx512.cpp
       ncx/ncx_cpu_expert_avx512vnni.cpp)
endif()
add_library(ncx_cpuexp STATIC ${_ncx_cpuexp_srcs})
target_include_directories(ncx_cpuexp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
target_compile_features(ncx_cpuexp PUBLIC cxx_std_20)
target_link_libraries(ncx_cpuexp PUBLIC Threads::Threads)
if(_nc_is_x86)
  target_compile_definitions(ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
  set_source_files_properties(ncx/ncx_cpu_expert_avx512vnni.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
  target_compile_options(ncx_cpuexp PRIVATE -O3)
  set_source_files_properties(ncx/ncx_cpu_expert_avx2.cpp ncx/ncx_cpu_expert_avx2q.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(ncx/ncx_cpu_expert_avx512.cpp PROPERTIES
                              COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
else()
  target_compile_options(ncx_cpuexp PRIVATE -O3)
endif()
target_link_libraries(ncx PRIVATE ncx_cpuexp)

add_executable(ncx_pool_policy_test ncx/ncx_pool_policy_test.cpp)
target_include_directories(ncx_pool_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
target_compile_features(ncx_pool_policy_test PRIVATE cxx_std_20)
target_compile_options(ncx_pool_policy_test PRIVATE -O2)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_pool_policy_test COMMAND $<TARGET_FILE:ncx_pool_policy_test>)
endif()

add_executable(ncx_ram_budget_test ncx/ncx_ram_budget_test.cpp)
target_include_directories(ncx_ram_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
target_compile_features(ncx_ram_budget_test PRIVATE cxx_std_20)
target_compile_options(ncx_ram_budget_test PRIVATE -O2)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_ram_budget_test COMMAND $<TARGET_FILE:ncx_ram_budget_test>)
endif()

add_executable(ncx_bench_json_test ncx/ncx_bench_json_test.cpp)
target_include_directories(ncx_bench_json_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
target_compile_features(ncx_bench_json_test PRIVATE cxx_std_20)
target_compile_options(ncx_bench_json_test PRIVATE -O2)
if(_nc_standalone OR STRATA_BUILD_TESTS)
  add_test(NAME ncx_bench_json_test COMMAND $<TARGET_FILE:ncx_bench_json_test>)
endif()

if(_nc_is_x86)
  add_executable(ncx_cpu_expert_diff_test ncx/ncx_cpu_expert_diff_test.cpp)
  target_include_directories(ncx_cpu_expert_diff_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx)
  target_compile_definitions(ncx_cpu_expert_diff_test PRIVATE NCX_CPUX_HAVE_X86=1)
  target_link_libraries(ncx_cpu_expert_diff_test PRIVATE ncx_cpuexp Threads::Threads)
  target_compile_options(ncx_cpu_expert_diff_test PRIVATE -O3)
  if(_nc_standalone OR STRATA_BUILD_TESTS)
    add_test(NAME ncx_cpu_expert_diff_test COMMAND $<TARGET_FILE:ncx_cpu_expert_diff_test>)
  endif()
endif()

add_executable(ncx_cpu_expert_test ncx/ncx_cpu_expert_test.cpp ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
target_include_directories(ncx_cpu_expert_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(ncx_cpu_expert_test PRIVATE ncx_cpuexp ncx_zstd CUDA::cudart)
target_compile_options(ncx_cpu_expert_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
                       $<$<COMPILE_LANGUAGE:CXX>:-O2>)

# differential test of the grouped INT8 expert kernels against the frozen pre-optimisation implementation
# (takes a .strata pack, so it is not a CTest case: run it by hand on a real pack). NVIDIA-only, and only
# for sm_80+: the reference uses mma.sync s8 m16n8k32 and the MXFP4 PRMT decode.
if(NOT NEMOCHONK_HIP)
  set(_ncx_diff_archs "")
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+" _n "${_a}")
    if(_n GREATER_EQUAL 80)
      list(APPEND _ncx_diff_archs "${_a}")
    endif()
  endforeach()
  if(_ncx_diff_archs)
    add_executable(ncx_expert_gpu_diff_test ncx/ncx_expert_gpu_diff_test.cu ncx/ncx_kernels.cu ncx/ncx_pack.cpp)
    set_target_properties(ncx_expert_gpu_diff_test PROPERTIES CUDA_ARCHITECTURES "${_ncx_diff_archs}")
    target_include_directories(ncx_expert_gpu_diff_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ncx ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(ncx_expert_gpu_diff_test PRIVATE ncx_zstd CUDA::cudart)
    target_compile_options(ncx_expert_gpu_diff_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  else()
    message(STATUS "ncx_expert_gpu_diff_test: skipped (no CUDA architecture >= 80 in ${CMAKE_CUDA_ARCHITECTURES})")
  endif()
endif()
