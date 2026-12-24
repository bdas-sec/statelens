"""HE-friendly classifier: projection + square activation, no attention."""

import torch
import torch.nn as nn


class HEFriendlyClassifier(nn.Module):
    """3-layer classifier using only HE-compatible operations.

    Architecture:
        projector: Linear(hidden_dim, projection_dim)
        pos_embed: Embedding(max_layers, projection_dim)
        mean pool over layers
        fc1: Linear(projection_dim, projection_dim)
        square activation: x * x
        fc2: Linear(projection_dim, 1)

    All operations are polynomial (matmul, add, square). No softmax,
    GELU, or ReLU. Compatible with CKKS homomorphic encryption.

    Encrypted inference latency: ~776ms on NVIDIA A40.
    """

    def __init__(self, hidden_dim, projection_dim=128, max_layers=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.projector = nn.Linear(hidden_dim, projection_dim)
        self.pos_embed = nn.Embedding(max_layers, projection_dim)
        self.fc1 = nn.Linear(projection_dim, projection_dim)
        self.fc2 = nn.Linear(projection_dim, 1)

    def forward(self, x):
        # x: (batch, L, hidden_dim)
        h = self.projector(x)
        positions = torch.arange(h.shape[1], device=h.device)
        h = h + self.pos_embed(positions)
        h = h.mean(dim=1)  # mean pool over layers
        h = self.fc1(h)
        h = h * h  # square activation
        return self.fc2(h)

    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x)).squeeze(-1)
