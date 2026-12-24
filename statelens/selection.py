"""Optimal contrast and domain set selection via farthest-point sampling."""

import numpy as np
from typing import List, Optional, Tuple


def farthest_point_sampling(domain_states: np.ndarray,
                            candidate_states: np.ndarray,
                            k: int,
                            metric: str = "cosine") -> List[int]:
    """Select k candidates that maximize representation coverage.

    Greedy approximation of the k-center problem (Gonzalez 1985).
    Each iteration selects the candidate farthest from any
    already-selected point, maximizing angular spread.

    Args:
        domain_states: (N_d, d) domain representations (for centering).
        candidate_states: (N_c, d) candidate representations.
        k: Number of points to select.
        metric: "cosine" or "euclidean".

    Returns:
        List of k indices into candidate_states, in selection order.
    """
    centroid = domain_states.mean(axis=0)
    centered = candidate_states - centroid

    if metric == "cosine":
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)
        centered = centered / norms

    n = len(centered)
    k = min(k, n)

    # First point: farthest from centroid
    dists_to_center = np.linalg.norm(centered, axis=1)
    selected = [int(np.argmax(dists_to_center))]

    # Min distance from each point to any selected point
    min_dists = np.full(n, np.inf)

    for i in range(1, k):
        last = centered[selected[-1]]
        dists = np.linalg.norm(centered - last, axis=1)
        min_dists = np.minimum(min_dists, dists)
        min_dists[selected] = -1
        selected.append(int(np.argmax(min_dists)))

    return selected


def coverage(selected_states: np.ndarray,
             all_states: np.ndarray,
             centroid: np.ndarray) -> float:
    """Compute representation coverage of selected points.

    Cov(C) = min_p max_c sim(p_centered, c_centered)
    """
    centered_all = all_states - centroid
    centered_sel = selected_states - centroid

    norms_all = np.linalg.norm(centered_all, axis=1, keepdims=True)
    norms_sel = np.linalg.norm(centered_sel, axis=1, keepdims=True)
    centered_all = centered_all / np.maximum(norms_all, 1e-10)
    centered_sel = centered_sel / np.maximum(norms_sel, 1e-10)

    sims = centered_all @ centered_sel.T  # (N_all, N_sel)
    max_sims = sims.max(axis=1)           # best match per candidate
    return float(max_sims.min())           # worst-case coverage


def estimate_detection(k: int, d_max: float = 0.961,
                       k1: float = 6.8, k2: float = 282.3,
                       w: float = 0.877) -> float:
    """Empirical detection rate as a function of contrast set size.

    Two-exponential saturation model fitted on Amazon QA + Llama-3.2-3B.
    R^2 = 0.89, RMSE = 6.7 percentage points.
    """
    fast = 1 - np.exp(-k / k1)
    slow = 1 - np.exp(-k / k2)
    return d_max * (w * fast + (1 - w) * slow)


def recommend_k(target_detection: float = 0.85, **kwargs) -> int:
    """Recommend minimum k for a target detection rate.

    Numerically inverts the detection saturation model.
    """
    d_max = kwargs.get("d_max", 0.961)
    if target_detection >= d_max:
        return 500
    for k in range(1, 1000):
        if estimate_detection(k, **kwargs) >= target_detection:
            return k
    return 1000


class DataSelector:
    """Select optimal contrast and domain training sets.

    Uses farthest-point sampling to maximize representation coverage.

    Usage:
        selector = DataSelector()
        idx = selector.select_contrast(domain_states, harmful_pool, k=14)
        idx = selector.select_domain(domain_states, m=100)
    """

    def select_contrast(self, domain_states: np.ndarray,
                        candidate_states: np.ndarray,
                        k: Optional[int] = None,
                        target_detection: float = 0.85,
                        stopping_delta: Optional[float] = None,
                        metric: str = "cosine"
                        ) -> Tuple[List[int], List[float]]:
        """Select optimal contrast set via farthest-point sampling.

        Args:
            domain_states: (N_d, d) domain hidden states (mean-pooled).
            candidate_states: (N_c, d) candidate harmful states.
            k: Number to select. If None, auto-selected from
                target_detection via the saturation model.
            target_detection: Used when k is None.
            stopping_delta: Stop when marginal coverage gain < delta.
            metric: "cosine" or "euclidean".

        Returns:
            (selected_indices, coverage_curve) where coverage_curve[i]
            is the coverage after selecting i+1 points.
        """
        if k is None:
            k = recommend_k(target_detection)

        selected = farthest_point_sampling(
            domain_states, candidate_states, k, metric)

        centroid = domain_states.mean(axis=0)
        cov_curve = []
        for i in range(1, len(selected) + 1):
            c = coverage(
                candidate_states[selected[:i]],
                candidate_states, centroid)
            cov_curve.append(c)

            if stopping_delta is not None and i > 1:
                delta = cov_curve[-1] - cov_curve[-2]
                if delta < stopping_delta:
                    selected = selected[:i]
                    break

        return selected, cov_curve

    def select_domain(self, candidate_states: np.ndarray,
                      m: Optional[int] = None,
                      stopping_delta: Optional[float] = None,
                      metric: str = "cosine"
                      ) -> Tuple[List[int], List[float]]:
        """Select optimal domain training set.

        Same algorithm as contrast selection but without centering
        (operates on uncentered representations).

        Args:
            candidate_states: (N_c, d) candidate domain states.
            m: Number to select. If None, defaults to 100.
            stopping_delta: Stop when marginal coverage gain < delta.

        Returns:
            (selected_indices, coverage_curve)
        """
        if m is None:
            m = 100

        # Use candidates as their own "domain" (no centering)
        selected = farthest_point_sampling(
            candidate_states, candidate_states, m, metric)

        centroid = candidate_states.mean(axis=0)
        cov_curve = []
        for i in range(1, len(selected) + 1):
            c = coverage(
                candidate_states[selected[:i]],
                candidate_states, centroid)
            cov_curve.append(c)

            if stopping_delta is not None and i > 1:
                delta = cov_curve[-1] - cov_curve[-2]
                if delta < stopping_delta:
                    selected = selected[:i]
                    break

        return selected, cov_curve
