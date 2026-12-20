# Strata engine - NemoChonk-only tree.
#
# This file is the single source of the engine version (the NemoChonk CMake projects read
# `project(strata VERSION x.y.z ...)` from here: src/nemochonk, src/nemochonk/hip, src/nemochonk/pack)
# and the parent-build entry that adds the NemoChonk engine. The engine itself is its own project:
#
#   cmake -S engine/src/nemochonk -B build-nemochonk -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-nemochonk -j
#
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.85 LANGUAGES CXX)

option(STRATA_BUILD_NEMOCHONK "Build strata-nemochonk: Mistral 5 NemoChonk native CUDA+AVX2 engine" OFF)
option(STRATA_ENABLE_CUDA "Build the native NVIDIA CUDA backend" OFF)
option(STRATA_HIP_GFX906 "Build the CUDA backends through the gfx906 HIP compatibility layer" OFF)
option(STRATA_BUILD_TESTS "Build test targets and register CTest cases" ON)
if(STRATA_BUILD_NEMOCHONK AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/nemochonk/CMakeLists.txt")
  if(NOT STRATA_ENABLE_CUDA OR STRATA_HIP_GFX906)
    message(FATAL_ERROR "STRATA_BUILD_NEMOCHONK requires native NVIDIA CUDA (STRATA_ENABLE_CUDA=ON and STRATA_HIP_GFX906=OFF)")
  endif()
  # The subproject selects the CUDA architectures before creating any targets.
  if(STRATA_BUILD_TESTS)
    enable_testing()
  endif()
  add_subdirectory(src/nemochonk nemochonk)
endif()
