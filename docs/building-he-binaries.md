# Building HE Binaries

Encrypted inference requires C++ binaries built with CUDA support. This page covers the build process.

## Prerequisites

| Dependency | Purpose | Install |
|---|---|---|
| CUDA Toolkit | GPU compute | [nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads) |
| CMake >= 3.26 | Build system | [cmake.org/download](https://cmake.org/download/) |
| Rust (stable + nightly) | HEonGPU dependency | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| Ninja | Build tool | `pip install ninja` |
| NTL | Number Theory Library | Build from source (see below) |
| GMP | GNU Multiple Precision | `apt install libgmp-dev` or build from source |
| HEonGPU | GPU CKKS library | Clone from GitHub |

## Quick Build

```bash
# 1. Clone HEonGPU
git clone --recursive https://github.com/Alisah-Ozcan/HEonGPU.git ~/HEonGPU

# 2. Build StateLens HE binaries
./scripts/build_heongpu.sh ~/HEonGPU 86
```

The second argument is the CUDA compute capability of your GPU:

| GPU | Compute Capability |
|---|---|
| A40 | 86 |
| A100 | 80 |
| V100 | 70 |
| RTX 4090 | 89 |
| RTX 3090 | 86 |

Binaries are installed to `~/.statelens/bin/`. StateLens finds them automatically.

## Building NTL From Source

If `libntl-dev` is not available via your package manager:

```bash
cd /tmp
wget https://libntl.org/ntl-11.5.1.tar.gz
tar xzf ntl-11.5.1.tar.gz
cd ntl-11.5.1/src
./configure PREFIX=$HOME/.local --disable-shared
make -j$(nproc)
make install
```

## Building GMP From Source

If `libgmp-dev` is not available:

```bash
cd /tmp
wget https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz
tar xf gmp-6.3.0.tar.xz
cd gmp-6.3.0
./configure --prefix=$HOME/.local
make -j$(nproc)
make install
```

## Manual Build

If the build script doesn't work for your setup:

```bash
cd statelens/cpp
mkdir build && cd build
export PATH=/usr/local/cuda/bin:$PATH
export CPATH=$HOME/.local/include:$CPATH
export LIBRARY_PATH=$HOME/.local/lib:$LIBRARY_PATH

cmake .. \
    -DHEONGPU_DIR=$HOME/HEonGPU \
    -DCMAKE_CUDA_ARCHITECTURES=86

make -j$(nproc)

# Install
mkdir -p ~/.statelens/bin
cp he_inference_simple he_inference_attn ~/.statelens/bin/
```

## Verifying the Build

```python
from statelens.encryption.binary_manager import print_diagnostics
print_diagnostics()
```

Expected output:
```
StateLens HE Dependency Check
========================================
  cuda                 OK
  cuda_version         release 12.4
  cmake                True
  ninja                True
  ntl                  True
  gmp                  True
  heongpu_source       /home/user/HEonGPU
  binary_simple        /home/user/.statelens/bin/he_inference_simple
  binary_attention     /home/user/.statelens/bin/he_inference_attn
```

## Troubleshooting

**"libhwloc.so not found"**: HEonGPU links against hwloc. Build it:
```bash
cd /tmp && wget https://download.open-mpi.org/release/hwloc/v2.11/hwloc-2.11.2.tar.gz
tar xzf hwloc-2.11.2.tar.gz && cd hwloc-2.11.2
./configure --prefix=$HOME/.local && make -j$(nproc) && make install
```

**"librmm.so not found"**: Set `LD_LIBRARY_PATH` to include the HEonGPU build deps:
```bash
export LD_LIBRARY_PATH=$HOME/HEonGPU/build/_deps/rmm-build:$LD_LIBRARY_PATH
```

**"Rust nightly not found"**: Install it:
```bash
rustup toolchain install nightly
```

**Build hangs or OOM**: Building HEonGPU (which includes LLVM) requires ~15GB of disk space and ~8GB of RAM. Reduce parallel jobs: `make -j2` instead of `make -j$(nproc)`.
