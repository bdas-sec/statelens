#!/bin/bash
# Build StateLens HE inference binaries from source.
#
# Prerequisites:
#   - NVIDIA GPU with CUDA toolkit (nvcc)
#   - CMake >= 3.26
#   - Rust (stable + nightly): curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
#   - NTL: built from source or apt install libntl-dev
#   - GMP: apt install libgmp-dev
#   - HEonGPU source: git clone --recursive https://github.com/Alisah-Ozcan/HEonGPU.git
#
# Usage:
#   ./build_heongpu.sh [HEONGPU_DIR] [CUDA_ARCH]
#
# Example:
#   ./build_heongpu.sh ~/research/HEonGPU 86

set -e

HEONGPU_DIR="${1:-$HOME/research/HEonGPU}"
CUDA_ARCH="${2:-86}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$SCRIPT_DIR/../cpp"
BUILD_DIR="$CPP_DIR/build"
INSTALL_DIR="$HOME/.statelens/bin"

echo "=== StateLens HE Build ==="
echo "HEonGPU: $HEONGPU_DIR"
echo "CUDA arch: $CUDA_ARCH"
echo "Build dir: $BUILD_DIR"
echo "Install dir: $INSTALL_DIR"
echo ""

# Check prerequisites
check_cmd() {
    if ! command -v "$1" &>/dev/null; then
        echo "ERROR: $1 not found. $2"
        exit 1
    fi
}

check_cmd nvcc "Install CUDA toolkit: https://developer.nvidia.com/cuda-downloads"
check_cmd cmake "Install CMake >= 3.26: https://cmake.org/download/"
check_cmd rustc "Install Rust: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
check_cmd ninja "pip install ninja"

if [ ! -f "$HEONGPU_DIR/CMakeLists.txt" ]; then
    echo "ERROR: HEonGPU not found at $HEONGPU_DIR"
    echo "Clone it: git clone --recursive https://github.com/Alisah-Ozcan/HEonGPU.git $HEONGPU_DIR"
    exit 1
fi

# Ensure Rust nightly is available
rustup toolchain install nightly 2>/dev/null || true

# Build
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

export PATH="/usr/local/cuda/bin:$PATH"
export CPATH="$HOME/.local/include:$CPATH"
export LIBRARY_PATH="$HOME/.local/lib:$LIBRARY_PATH"

echo "Configuring..."
cmake .. \
    -DHEONGPU_DIR="$HEONGPU_DIR" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    2>&1 | tail -5

echo ""
echo "Building (this takes 5-10 minutes)..."
make -j"$(nproc)" 2>&1 | tail -10

# Install
mkdir -p "$INSTALL_DIR"
cp he_inference_simple he_inference_attn "$INSTALL_DIR/"

echo ""
echo "=== Build complete ==="
echo "Binaries installed to: $INSTALL_DIR"
echo "  $INSTALL_DIR/he_inference_simple"
echo "  $INSTALL_DIR/he_inference_attn"
echo ""
echo "StateLens will automatically find them."
