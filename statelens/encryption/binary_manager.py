"""Find, validate, and build HEonGPU C++ inference binaries."""

import os
import shutil
import subprocess
from pathlib import Path


BINARY_NAMES = {
    "simple": "he_inference_simple",
    "attention": "he_inference_attn",
}

DEFAULT_BIN_DIR = Path.home() / ".statelens" / "bin"


def find_binary(architecture: str) -> str:
    """Find the HE inference binary for the given architecture.

    Search order:
        1. $STATELENS_HE_BINARY_SIMPLE or $STATELENS_HE_BINARY_ATTN
        2. ~/.statelens/bin/
        3. Package cpp/ directory (if built in-tree)

    Returns:
        Path to the binary.

    Raises:
        FileNotFoundError with diagnostic message.
    """
    name = BINARY_NAMES.get(architecture)
    if name is None:
        raise ValueError(f"Unknown architecture: {architecture}")

    # Check environment variable
    env_key = f"STATELENS_HE_BINARY_{architecture.upper()}"
    env_path = os.environ.get(env_key)
    if env_path and os.path.isfile(env_path):
        return env_path

    # Check ~/.statelens/bin/
    default_path = DEFAULT_BIN_DIR / name
    if default_path.is_file():
        return str(default_path)

    # Check package cpp/ directory
    pkg_dir = Path(__file__).parent.parent.parent / "cpp" / "build" / name
    if pkg_dir.is_file():
        return str(pkg_dir)

    raise FileNotFoundError(
        f"HE inference binary '{name}' not found.\n\n"
        f"Searched:\n"
        f"  1. ${env_key} (not set)\n"
        f"  2. {DEFAULT_BIN_DIR / name} (not found)\n"
        f"  3. {pkg_dir} (not found)\n\n"
        f"To build from source:\n"
        f"  python -m statelens.encryption.build\n\n"
        f"Or manually:\n"
        f"  cd statelens/cpp && mkdir build && cd build\n"
        f"  cmake .. -DCMAKE_CUDA_ARCHITECTURES=86\n"
        f"  make -j$(nproc)\n"
        f"  cp he_inference_simple he_inference_attn ~/.statelens/bin/\n"
    )


def check_dependencies() -> dict:
    """Check system dependencies for HE inference.

    Returns:
        Dictionary with availability status of each dependency.
    """
    result = {}

    # CUDA
    result["cuda"] = shutil.which("nvcc") is not None
    if result["cuda"]:
        try:
            out = subprocess.run(
                ["nvcc", "--version"], capture_output=True, text=True)
            for line in out.stdout.split("\n"):
                if "release" in line.lower():
                    result["cuda_version"] = line.strip()
                    break
        except Exception:
            pass

    # CMake
    result["cmake"] = shutil.which("cmake") is not None

    # Ninja
    result["ninja"] = shutil.which("ninja") is not None

    # NTL
    for path in ["/usr/local/include/NTL", str(Path.home() / ".local/include/NTL")]:
        if os.path.isdir(path):
            result["ntl"] = True
            result["ntl_path"] = path
            break
    else:
        result["ntl"] = False

    # GMP
    result["gmp"] = any(
        os.path.isfile(os.path.join(d, "libgmp.so"))
        for d in ["/usr/lib", "/usr/local/lib",
                   str(Path.home() / ".local/lib")]
    )

    # HEonGPU source
    heongpu_paths = [
        Path.home() / "research" / "HEonGPU",
        Path.home() / "HEonGPU",
        Path(__file__).parent.parent.parent / "third_party" / "HEonGPU",
    ]
    for p in heongpu_paths:
        if (p / "CMakeLists.txt").is_file():
            result["heongpu_source"] = str(p)
            break
    else:
        result["heongpu_source"] = None

    # Binaries
    for arch, name in BINARY_NAMES.items():
        try:
            result[f"binary_{arch}"] = find_binary(arch)
        except FileNotFoundError:
            result[f"binary_{arch}"] = None

    return result


def print_diagnostics():
    """Print a human-readable diagnostic report."""
    deps = check_dependencies()
    print("StateLens HE Dependency Check")
    print("=" * 40)
    for key, val in deps.items():
        status = "OK" if val else "MISSING"
        if isinstance(val, str):
            status = val
        elif val is None:
            status = "NOT FOUND"
        print(f"  {key:<20} {status}")
