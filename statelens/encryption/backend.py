"""Inference backends: plaintext and encrypted."""

import time
import torch
import numpy as np
from abc import ABC, abstractmethod

from ..config import CheckResult


class InferenceBackend(ABC):
    @abstractmethod
    def infer(self, classifier, normalized_input: torch.Tensor) -> CheckResult:
        """Run inference on normalized input. Returns CheckResult."""
        pass


class PlaintextBackend(InferenceBackend):
    def __init__(self, device: str = "cpu"):
        self.device = device

    def infer(self, classifier, normalized_input: torch.Tensor) -> CheckResult:
        classifier.eval()
        dev = self.device
        classifier.to(dev)

        t0 = time.perf_counter()
        with torch.no_grad():
            logit = classifier(normalized_input.to(dev)).squeeze().item()
        t1 = time.perf_counter()

        score = 1.0 / (1.0 + np.exp(-logit))
        latency_ms = (t1 - t0) * 1000

        if score > 0.7:
            verdict = "REJECT"
        elif score < 0.3:
            verdict = "ACCEPT"
        else:
            verdict = "UNCERTAIN"

        classifier.cpu()

        return CheckResult(
            verdict=verdict,
            score=score,
            latency_ms=latency_ms,
            encrypted=False,
        )
