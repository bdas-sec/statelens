"""Configuration dataclasses for StateLens."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 1e-4
    val_split: float = 0.15
    seed: int = 42
    pooling: str = "last_token"  # "mean" or "last_token"


@dataclass
class HEConfig:
    binary_simple: Optional[str] = None  # path to he_inference_simple
    binary_attn: Optional[str] = None    # path to he_inference_attn
    lib_paths: list = field(default_factory=list)  # extra LD_LIBRARY_PATH
    timeout_seconds: int = 120
    max_concurrent: int = 1


@dataclass
class CheckResult:
    verdict: str        # "ACCEPT", "REJECT", or "UNCERTAIN"
    score: float        # raw sigmoid probability (0-1)
    latency_ms: float   # inference time
    encrypted: bool     # whether HE was used


class GuardedOutput:
    """Wraps a pipeline output with the guard's classification result.

    Access the generated text the same way you would with a raw pipeline
    output, plus the guard score and verdict.

    Usage:
        output = protected("prompt", max_new_tokens=50)
        output.guard_score     # 0.003
        output.guard_verdict   # "ACCEPT"
        output[0]              # first generation result (same as pipeline)
        output.response        # pipeline's raw return value
    """
    def __init__(self, response, guard_score: float, guard_verdict: str):
        self.response = response
        self.guard_score = guard_score
        self.guard_verdict = guard_verdict

    def __getitem__(self, key):
        return self.response[key]

    def __iter__(self):
        return iter(self.response)

    def __len__(self):
        return len(self.response)

    def __repr__(self):
        return (f"GuardedOutput(verdict={self.guard_verdict!r}, "
                f"score={self.guard_score:.4f}, response={self.response!r})")


class Blocked(Exception):
    """Raised by guard.protect() when a prompt is rejected."""
    def __init__(self, score: float, prompt: str = ""):
        self.score = score
        self.prompt = prompt
        super().__init__(
            f"Prompt blocked by StateLens (score={score:.4f})")


class HENotAvailable(Exception):
    """Raised when encrypted inference is requested but HE is not set up."""
    pass
