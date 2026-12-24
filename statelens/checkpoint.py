"""Checkpoint save/load for trained guards."""

import torch
from datetime import datetime
from typing import Optional


VERSION = "0.1.0"


def save_checkpoint(path: str, classifier, norm_mean, norm_std,
                    architecture: str, hidden_dim: int,
                    projection_dim: int = 128,
                    pooling: str = "last_token",
                    layer_indices: Optional[list] = None,
                    model_name: str = "",
                    domain: str = "",
                    threshold: float = 0.5,
                    train_stats: Optional[dict] = None):
    checkpoint = {
        "state_dict": classifier.state_dict(),
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "architecture": architecture,
        "hidden_dim": hidden_dim,
        "projection_dim": projection_dim,
        "pooling": pooling,
        "layer_indices": layer_indices,
        "model_name": model_name,
        "domain": domain,
        "threshold": threshold,
        "train_stats": train_stats or {},
        "statelens_version": VERSION,
        "created": datetime.now().isoformat(),
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str) -> dict:
    checkpoint = torch.load(path, weights_only=False, map_location="cpu")

    required = ["state_dict", "norm_mean", "norm_std", "architecture",
                 "hidden_dim"]
    for key in required:
        if key not in checkpoint:
            raise ValueError(
                f"Invalid checkpoint: missing '{key}'. "
                f"File may not be a StateLens checkpoint.")

    # Defaults for backward compatibility
    checkpoint.setdefault("projection_dim", 128)
    checkpoint.setdefault("pooling", "last_token")
    checkpoint.setdefault("threshold", 0.5)
    checkpoint.setdefault("statelens_version", "unknown")

    return checkpoint
