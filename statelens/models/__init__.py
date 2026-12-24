"""Classifier model registry."""

from .he_friendly import HEFriendlyClassifier
from .squared_attention import SquaredAttentionClassifier


_REGISTRY = {
    "simple": HEFriendlyClassifier,
    "attention": SquaredAttentionClassifier,
}


def get_classifier(architecture: str, hidden_dim: int, **kwargs):
    if architecture not in _REGISTRY:
        raise ValueError(
            f"Unknown architecture '{architecture}'. "
            f"Choose from: {list(_REGISTRY.keys())}")
    return _REGISTRY[architecture](hidden_dim, **kwargs)
