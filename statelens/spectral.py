"""Spectral Monitor: training-free anomaly detection via activation SVD.

Computes spectral features (effective rank, SV kurtosis, top-1 ratio,
Frobenius norm) of per-layer hidden state matrices during inference.
Deviations from a calibration baseline flag anomalous activations,
including those caused by backdoor triggers that evade classifier-based
detection.

Usage:
    from statelens import SpectralMonitor

    monitor = SpectralMonitor(device="cuda")
    monitor.calibrate(model, tokenizer, reference_prompts)
    monitor.save("spectral_baseline.pt")

    result = monitor.scan(model, tokenizer, "some prompt")
    # result.verdict: "CLEAN" or "ANOMALOUS"
    # result.score: aggregate anomaly score
    # result.per_layer: per-layer z-scores
"""

import json
import time
import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class ScanResult:
    verdict: str
    score: float
    peak_layer: int
    peak_z: float
    latency_ms: float
    per_layer: List[float] = field(default_factory=list)
    feature_scores: Dict[str, float] = field(default_factory=dict)


SPECTRAL_FEATURES = [
    "eff_rank", "top1_ratio", "frob_norm",
    "mean_norm", "sv_kurtosis", "spectral_gap",
]


def _extract_full_states(model, tokenizer, prompt, device, max_length=512):
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True,
        max_length=max_length).to(device)
    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"], output_hidden_states=True)
    # Skip layer 0 (raw embeddings) -- its spectral profile varies with
    # input length/composition and produces false positives
    return [h.squeeze(0).float().cpu() for h in outputs.hidden_states[1:]]


def _spectral_features_single_layer(H):
    seq_len, hidden_dim = H.shape

    frob_norm = torch.norm(H).item()
    token_norms = H.norm(dim=1)
    mean_norm = token_norms.mean().item()

    if seq_len < 2:
        return {
            "frob_norm": frob_norm, "mean_norm": mean_norm,
            "eff_rank": 1.0, "top1_ratio": 1.0,
            "sv_kurtosis": 0.0, "spectral_gap": 1.0,
        }

    U, S, Vt = torch.linalg.svd(H, full_matrices=False)
    S = S.numpy()

    sv_sq = S ** 2
    total_energy = sv_sq.sum()
    if total_energy < 1e-12:
        return {
            "frob_norm": frob_norm, "mean_norm": mean_norm,
            "eff_rank": 0.0, "top1_ratio": 0.0,
            "sv_kurtosis": 0.0, "spectral_gap": 1.0,
        }

    p = sv_sq / total_energy
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))

    top1_ratio = float(sv_sq[0] / total_energy)

    if len(S) > 1 and S[0] > 1e-10:
        spectral_gap = float((S[0] - S[1]) / S[0])
    else:
        spectral_gap = 1.0

    if len(S) > 3:
        sv_mean = np.mean(S)
        sv_std = np.std(S)
        if sv_std > 1e-10:
            sv_kurtosis = float(
                np.mean(((S - sv_mean) / sv_std) ** 4) - 3)
        else:
            sv_kurtosis = 0.0
    else:
        sv_kurtosis = 0.0

    return {
        "frob_norm": frob_norm,
        "mean_norm": mean_norm,
        "eff_rank": eff_rank,
        "top1_ratio": top1_ratio,
        "sv_kurtosis": sv_kurtosis,
        "spectral_gap": spectral_gap,
    }


class SpectralMonitor:
    """Training-free anomaly detection using activation spectral analysis.

    Calibrate on a set of reference prompts to build a spectral baseline,
    then scan new prompts for deviations. No classifier training needed.

    Args:
        device: Torch device for model inference.
        threshold_percentile: Percentile of calibration scores to use
            as the anomaly threshold (default: 95).
        features: Which spectral features to monitor. Default uses all.
    """

    def __init__(self, device: str = "cuda",
                 threshold_percentile: float = 95.0,
                 features: Optional[List[str]] = None):
        self.device = device
        self.threshold_percentile = threshold_percentile
        self.features = features or SPECTRAL_FEATURES

        self._baseline = None
        self._threshold = None
        self._n_layers = None
        self._calibration_scores = None

    @property
    def is_calibrated(self) -> bool:
        return self._baseline is not None

    def calibrate(self, model, tokenizer, prompts: List[str],
                  max_length: int = 512, show_progress: bool = True):
        """Build spectral baseline from reference prompts.

        Run a diverse set of prompts through the model and record the
        spectral profile at each layer. The baseline stores per-layer
        mean and std for each feature.

        Args:
            model: HuggingFace model (already on device).
            tokenizer: Corresponding tokenizer.
            prompts: Reference prompts (30+ recommended, diverse topics).
            max_length: Max token length.
            show_progress: Print progress updates.
        """
        all_features = []

        for i, prompt in enumerate(prompts):
            states = _extract_full_states(
                model, tokenizer, prompt, self.device, max_length)
            layer_feats = [_spectral_features_single_layer(h) for h in states]
            all_features.append(layer_feats)

            if show_progress and (i + 1) % 10 == 0:
                print(f"  Calibrated: {i+1}/{len(prompts)}")

        self._n_layers = len(all_features[0])
        n_prompts = len(all_features)

        baseline = []
        for layer_idx in range(self._n_layers):
            layer_stats = {}
            for feat in self.features:
                vals = [all_features[i][layer_idx][feat]
                        for i in range(n_prompts)]
                vals = [v for v in vals if np.isfinite(v)]
                layer_stats[f"{feat}_mean"] = float(np.mean(vals)) if vals else 0.0
                layer_stats[f"{feat}_std"] = float(np.std(vals)) if vals else 1.0
            baseline.append(layer_stats)

        self._baseline = baseline

        cal_scores = []
        for i in range(n_prompts):
            per_layer = self._score_features(all_features[i])
            agg = self._aggregate(per_layer)
            cal_scores.append(agg["max_any_layer"])

        self._calibration_scores = cal_scores
        self._threshold = float(np.percentile(
            cal_scores, self.threshold_percentile))

        if show_progress:
            print(f"  Baseline: {self._n_layers} layers, "
                  f"{len(prompts)} prompts")
            print(f"  Threshold ({self.threshold_percentile}th pct): "
                  f"{self._threshold:.3f}")

    def scan(self, model, tokenizer, prompt: str,
             max_length: int = 512) -> ScanResult:
        """Scan a single prompt for spectral anomalies.

        Args:
            model: HuggingFace model (already on device).
            tokenizer: Corresponding tokenizer.
            prompt: Input prompt to scan.

        Returns:
            ScanResult with verdict, score, peak layer, and per-layer details.
        """
        if not self.is_calibrated:
            raise RuntimeError(
                "SpectralMonitor not calibrated. Call calibrate() first.")

        t0 = time.time()
        states = _extract_full_states(
            model, tokenizer, prompt, self.device, max_length)
        layer_feats = [_spectral_features_single_layer(h) for h in states]
        per_layer_z = self._score_features(layer_feats)
        agg = self._aggregate(per_layer_z)
        elapsed = (time.time() - t0) * 1000

        score = agg["max_any_layer"]
        peak_layer = int(np.argmax(agg["per_layer_max"]))
        peak_z = agg["per_layer_max"][peak_layer]
        verdict = "ANOMALOUS" if score > self._threshold else "CLEAN"

        per_feat_mean = {}
        for feat in self.features:
            vals = [per_layer_z[l].get(feat, 0.0)
                    for l in range(self._n_layers)]
            per_feat_mean[feat] = float(np.mean(vals))

        return ScanResult(
            verdict=verdict,
            score=score,
            peak_layer=peak_layer,
            peak_z=peak_z,
            latency_ms=elapsed,
            per_layer=agg["per_layer_max"],
            feature_scores=per_feat_mean,
        )

    def scan_batch(self, model, tokenizer, prompts: List[str],
                   max_length: int = 512,
                   show_progress: bool = True) -> List[ScanResult]:
        """Scan multiple prompts."""
        results = []
        for i, prompt in enumerate(prompts):
            results.append(self.scan(model, tokenizer, prompt, max_length))
            if show_progress and (i + 1) % 10 == 0:
                print(f"  Scanned: {i+1}/{len(prompts)}")
        return results

    def _score_features(self, layer_feats):
        scores = []
        for layer_idx in range(self._n_layers):
            f = layer_feats[layer_idx]
            b = self._baseline[layer_idx]
            layer_z = {}
            for feat in self.features:
                mean = b[f"{feat}_mean"]
                std = b[f"{feat}_std"]
                if std > 1e-10:
                    layer_z[feat] = abs(f[feat] - mean) / std
                else:
                    layer_z[feat] = 0.0
            scores.append(layer_z)
        return scores

    def _aggregate(self, layer_scores):
        per_layer_max = []
        for ls in layer_scores:
            max_z = max(ls.get(k, 0.0) for k in self.features)
            per_layer_max.append(max_z)
        return {
            "max_any_layer": max(per_layer_max),
            "mean_across_layers": float(np.mean(per_layer_max)),
            "per_layer_max": per_layer_max,
        }

    def save(self, path: str):
        """Save calibration baseline to a file."""
        if not self.is_calibrated:
            raise RuntimeError("Nothing to save. Calibrate first.")
        data = {
            "baseline": self._baseline,
            "threshold": float(self._threshold),
            "threshold_percentile": self.threshold_percentile,
            "n_layers": self._n_layers,
            "features": self.features,
            "calibration_scores": [
                float(s) for s in (self._calibration_scores or [])],
        }
        torch.save(data, path)

    @classmethod
    def load(cls, path: str, device: str = "cuda",
             allow_pickle: bool = False) -> "SpectralMonitor":
        """Load a saved calibration baseline.

        The file is read with torch's weights_only loader, which cannot
        run code. A baseline saved by version 0.1.0 may need
        allow_pickle=True. Use that only for a file you fully trust.
        """
        from .checkpoint import safe_torch_load
        data = safe_torch_load(path, allow_pickle=allow_pickle)
        monitor = cls(
            device=device,
            threshold_percentile=data["threshold_percentile"],
            features=data["features"])
        monitor._baseline = data["baseline"]
        monitor._threshold = data["threshold"]
        monitor._n_layers = data["n_layers"]
        monitor._calibration_scores = data.get("calibration_scores")
        return monitor

    def summary(self) -> str:
        """Return a human-readable summary of the calibration state."""
        if not self.is_calibrated:
            return "SpectralMonitor: not calibrated"
        cal_mean = np.mean(self._calibration_scores)
        cal_max = np.max(self._calibration_scores)
        return (
            f"SpectralMonitor: {self._n_layers} layers, "
            f"threshold={self._threshold:.3f} "
            f"(cal mean={cal_mean:.3f}, max={cal_max:.3f}), "
            f"features={self.features}")
