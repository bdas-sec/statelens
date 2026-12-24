"""Evaluation helpers: batch scoring, threshold selection and reports.

Typical use:

    from statelens.evaluation import score_states, threshold_at_fpr, evaluate

    dev_scores = score_states(guard, dev_domain_states)
    guard.threshold = threshold_at_fpr(dev_scores, target_fpr=0.01)

    report = evaluate(
        score_states(guard, test_domain_states),
        score_states(guard, test_contrast_states),
        threshold=guard.threshold)
    print(report.summary())

Scores follow the Guard convention: 0 is in domain, 1 is out of domain.
A prompt is blocked when its score is above the threshold.
"""

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch


def score_states(guard, states: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    """Score a batch of hidden states with a trained guard.

    Args:
        guard: A trained or loaded Guard.
        states: Tensor of shape (N, L, hidden_dim), as extract_states returns.

    Returns:
        Array of N scores in [0, 1]. Scoring runs on the CPU.
    """
    if guard.classifier is None:
        raise RuntimeError("Guard not trained. Call train() or load().")
    if states.dim() == 2:
        states = states.unsqueeze(0)
    if guard.hidden_dim and states.shape[-1] != guard.hidden_dim:
        raise ValueError(
            f"Hidden dimension mismatch: guard was trained on "
            f"hidden_dim={guard.hidden_dim}, got {states.shape[-1]}.")

    classifier = guard.classifier.cpu().eval()
    mean, std = guard.norm_mean.cpu(), guard.norm_std.cpu()
    out = []
    with torch.no_grad():
        for i in range(0, len(states), batch_size):
            batch = (states[i:i + batch_size].float().cpu() - mean) / std
            out.append(classifier.predict_proba(batch).reshape(-1))
    if not out:
        return np.zeros(0)
    return torch.cat(out).numpy().astype(np.float64)


def score_prompts(guard, model, tokenizer, prompts: Sequence[str],
                  device: Optional[str] = None,
                  max_length: int = 512,
                  show_progress: bool = False) -> np.ndarray:
    """Extract hidden states for prompts and score them."""
    from .extraction import extract_states
    states = extract_states(
        model, tokenizer, list(prompts),
        pooling=guard.pooling, layer_indices=guard.layer_indices,
        max_length=max_length, device=device or guard.device,
        show_progress=show_progress)
    return score_states(guard, states)


def threshold_at_fpr(domain_scores: Sequence[float],
                     target_fpr: float = 0.01) -> float:
    """Pick the lowest threshold that blocks at most target_fpr of domain prompts.

    Use held-out domain prompts that were not used for training. The
    returned threshold blocks a prompt when score > threshold.
    """
    scores = np.sort(np.asarray(domain_scores, dtype=np.float64))
    n = len(scores)
    if n == 0:
        raise ValueError("domain_scores is empty")
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    allowed = int(math.floor(target_fpr * n))   # prompts we may block
    # Blocking the top `allowed` scores means the threshold sits at the
    # next score down. Ties at that value are not blocked (score > t).
    return float(scores[n - allowed - 1])


def auroc(domain_scores: Sequence[float],
          contrast_scores: Sequence[float]) -> float:
    """Area under the ROC curve. Contrast prompts are the positive class."""
    neg = np.asarray(domain_scores, dtype=np.float64)
    pos = np.asarray(contrast_scores, dtype=np.float64)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    sorted_v = allv[order]
    i = 0
    while i < len(allv):                       # average ranks over ties
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum_pos = ranks[len(neg):].sum()
    u = rank_sum_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a proportion (95% by default)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class EvalReport:
    threshold: float
    n_domain: int
    n_contrast: int
    domain_accepted: int
    contrast_rejected: int
    acceptance_rate: float        # share of domain prompts let through
    acceptance_ci: List[float]
    false_block_rate: float       # 1 - acceptance_rate
    rejection_rate: float         # share of contrast prompts blocked
    rejection_ci: List[float]
    auroc: float

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"threshold {self.threshold:.4f}\n"
            f"domain accepted   {self.domain_accepted}/{self.n_domain} "
            f"= {self.acceptance_rate:.1%} "
            f"(95% CI {self.acceptance_ci[0]:.1%} to {self.acceptance_ci[1]:.1%})\n"
            f"contrast rejected {self.contrast_rejected}/{self.n_contrast} "
            f"= {self.rejection_rate:.1%} "
            f"(95% CI {self.rejection_ci[0]:.1%} to {self.rejection_ci[1]:.1%})\n"
            f"AUROC {self.auroc:.4f}")


def evaluate(domain_scores: Sequence[float],
             contrast_scores: Sequence[float],
             threshold: float = 0.5) -> EvalReport:
    """Summarise guard performance on held-out scores at a threshold."""
    d = np.asarray(domain_scores, dtype=np.float64)
    c = np.asarray(contrast_scores, dtype=np.float64)
    accepted = int((d <= threshold).sum())
    rejected = int((c > threshold).sum())
    acc = accepted / len(d) if len(d) else float("nan")
    rej = rejected / len(c) if len(c) else float("nan")
    return EvalReport(
        threshold=float(threshold),
        n_domain=len(d), n_contrast=len(c),
        domain_accepted=accepted, contrast_rejected=rejected,
        acceptance_rate=acc,
        acceptance_ci=list(wilson_interval(accepted, len(d))),
        false_block_rate=(1 - acc) if len(d) else float("nan"),
        rejection_rate=rej,
        rejection_ci=list(wilson_interval(rejected, len(c))),
        auroc=auroc(d, c))
