cmake_minimum_required(VERSION 3.26.4 FATAL_ERROR)
project(statelens_he LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)

# HEonGPU source directory
if(NOT DEFINED HEONGPU_DIR)
    set(HEONGPU_DIR "$ENV{HOME}/research/HEonGPU"
        CACHE PATH "Path to HEonGPU source")
endif()

if(NOT EXISTS "${HEONGPU_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "HEonGPU not found at ${HEONGPU_DIR}\n"
        "Clone it: git clone --recursive https://github.com/Alisah-Ozcan/HEonGPU.git\n"
        "Or set -DHEONGPU_DIR=/path/to/HEonGPU")
endif()

set(HEonGPU_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(HEonGPU_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HEonGPU_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(${HEONGPU_DIR} ${CMAKE_CURRENT_BINARY_DIR}/heongpu_build)

# Simple (no attention) inference binary
add_executable(he_inference_simple he_inference_simple.cpp)
target_link_libraries(he_inference_simple PRIVATE heongpu)
target_link_libraries(he_inference_simple PRIVATE
    -L$ENV{HOME}/.local/lib -lntl -lgmp)

# Attention inference binary
add_executable(he_inference_attn he_inference_attn.cpp)
target_link_libraries(he_inference_attn PRIVATE heongpu)
target_link_libraries(he_inference_attn PRIVATE
    -L$ENV{HOME}/.local/lib -lntl -lgmp)

# Install to ~/.statelens/bin/
install(TARGETS he_inference_simple he_inference_attn
        RUNTIME DESTINATION $ENV{HOME}/.statelens/bin)
