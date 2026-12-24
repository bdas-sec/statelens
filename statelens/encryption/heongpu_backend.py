"""HEonGPU encrypted inference backend."""

import os
import time
import struct
import tempfile
import subprocess
import numpy as np
import torch

from ..config import CheckResult, HEConfig
from .backend import InferenceBackend
from .binary_manager import find_binary
from .weight_export import (export_simple_weights, export_attention_weights,
                            save_sample_bin)


class HEonGPUBackend(InferenceBackend):
    """Run inference via HEonGPU C++ binary over subprocess.

    The binary receives weights and a sample as binary files,
    runs CKKS encrypted inference on GPU, and returns the score.
    """

    def __init__(self, architecture: str, classifier, norm_mean, norm_std,
                 config: HEConfig = None):
        self.architecture = architecture
        self.config = config or HEConfig()
        self.binary_path = find_binary(architecture)

        # Export weights once
        self._weights_dir = tempfile.mkdtemp(prefix="statelens_he_")
        if architecture == "simple":
            # Simple model needs mean-pooled weights with fc0 as the projector
            export_simple_weights(
                classifier, norm_mean, norm_std, self._weights_dir)
        elif architecture == "attention":
            export_attention_weights(classifier, self._weights_dir)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")

        self._norm_mean = norm_mean
        self._norm_std = norm_std
        self._classifier = classifier

        # Build LD_LIBRARY_PATH
        lib_paths = list(self.config.lib_paths)
        home = os.path.expanduser("~")
        for candidate in [
            f"{home}/research/HEonGPU/build/_deps/rmm-build",
            f"{home}/.local/lib",
        ]:
            if os.path.isdir(candidate):
                lib_paths.append(candidate)
        self._ld_path = ":".join(lib_paths)

    def infer(self, classifier, normalized_input: torch.Tensor) -> CheckResult:
        """Run encrypted inference on a single normalized sample."""

        if self.architecture == "simple":
            # Mean pool over layers, flatten to 1D
            sample = normalized_input.squeeze(0).mean(dim=0)  # (d,)
            return self._run_binary(sample.numpy())
        elif self.architecture == "attention":
            # Client-side: project + pos_embed
            projected = self._classifier.project_and_pos(normalized_input)
            sample = projected.squeeze(0)  # (L, proj_dim)
            return self._run_binary(sample.numpy())

    def _run_binary(self, sample_np: np.ndarray) -> CheckResult:
        # Write sample to temp file
        fd, sample_path = tempfile.mkstemp(
            prefix="statelens_sample_", suffix=".bin")
        try:
            save_sample_bin(sample_np, sample_path)

            env = os.environ.copy()
            if self._ld_path:
                env["LD_LIBRARY_PATH"] = (
                    self._ld_path + ":" + env.get("LD_LIBRARY_PATH", ""))

            t0 = time.perf_counter()
            result = subprocess.run(
                [self.binary_path, self._weights_dir, sample_path],
                capture_output=True, text=True, env=env,
                timeout=self.config.timeout_seconds)
            t1 = time.perf_counter()

            if result.returncode != 0:
                raise RuntimeError(
                    f"HE inference failed (exit {result.returncode}):\n"
                    f"{result.stderr[:500]}")

            score = None
            he_time = None
            for line in result.stdout.strip().split("\n"):
                if line.startswith("SCORE:"):
                    score = float(line.split(":")[1].strip())
                elif line.startswith("TIME_MS:"):
                    he_time = float(line.split(":")[1].strip())

            if score is None:
                raise RuntimeError(
                    f"HE binary produced no SCORE output:\n"
                    f"stdout: {result.stdout[:200]}\n"
                    f"stderr: {result.stderr[:200]}")

            prob = 1.0 / (1.0 + np.exp(-score))
            latency = he_time if he_time else (t1 - t0) * 1000

            if prob > 0.7:
                verdict = "REJECT"
            elif prob < 0.3:
                verdict = "ACCEPT"
            else:
                verdict = "UNCERTAIN"

            return CheckResult(
                verdict=verdict,
                score=prob,
                latency_ms=latency,
                encrypted=True,
            )
        finally:
            os.close(fd)
            os.unlink(sample_path)

    def __del__(self):
        import shutil
        if hasattr(self, '_weights_dir') and os.path.isdir(self._weights_dir):
            shutil.rmtree(self._weights_dir, ignore_errors=True)
