"""StateLens: Domain drift detection for neural network hidden states.

Usage:
    from statelens import Guard, DataSelector, extract_states

    guard = Guard(architecture="attention", device="cuda")
    guard.train(safe_prompts, harmful_prompts, model_name="...")
    guard.save("my_guard.pt")

    result = guard.check("some prompt", model=model, tokenizer=tokenizer)
    result = guard.check("some prompt", encrypted=True, model=model, tokenizer=tokenizer)

    protected = guard.protect(pipeline)
"""

from .guard import Guard
from .selection import DataSelector
from .extraction import extract_states, extract_single
from .config import CheckResult, GuardedOutput, Blocked, HENotAvailable
from .spectral import SpectralMonitor, ScanResult
from .evaluation import (
    evaluate, score_states, score_prompts, threshold_at_fpr, EvalReport)

__version__ = "0.2.1"
__all__ = [
    "Guard", "DataSelector", "extract_states", "extract_single",
    "CheckResult", "GuardedOutput", "Blocked", "HENotAvailable",
    "SpectralMonitor", "ScanResult",
    "evaluate", "score_states", "score_prompts", "threshold_at_fpr",
    "EvalReport",
]
