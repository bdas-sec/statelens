"""Squared attention classifier: attention with x^2 instead of softmax."""

import torch
import torch.nn as nn


class SquaredAttentionClassifier(nn.Module):
    """Classifier with squared attention, fully HE-compatible.

    Replaces softmax with score^2 / sum(score^2). All operations are
    polynomial (matmul, add, square, divide).

    Architecture:
        projector: Linear(hidden_dim, projection_dim)
        pos_embed: Embedding(max_layers, projection_dim)
        Q, K, V: Linear(projection_dim, projection_dim) each
        attention: scores^2 / sum(scores^2)
        output projection: Linear(projection_dim, projection_dim)
        mean pool over layers
        fc1: Linear(projection_dim, projection_dim)
        square activation: x * x
        fc2: Linear(projection_dim, 1)

    Encrypted inference latency: ~16s on NVIDIA A40.
    """

    def __init__(self, hidden_dim, projection_dim=128, max_layers=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.projector = nn.Linear(hidden_dim, projection_dim)
        self.pos_embed = nn.Embedding(max_layers, projection_dim)
        self.wq = nn.Linear(projection_dim, projection_dim)
        self.wk = nn.Linear(projection_dim, projection_dim)
        self.wv = nn.Linear(projection_dim, projection_dim)
        self.wo = nn.Linear(projection_dim, projection_dim)
        self.fc1 = nn.Linear(projection_dim, projection_dim)
        self.fc2 = nn.Linear(projection_dim, 1)

    def forward(self, x):
        # x: (batch, L, hidden_dim)
        h = self.projector(x)
        positions = torch.arange(h.shape[1], device=h.device)
        h = h + self.pos_embed(positions)

        Q = self.wq(h)
        K = self.wk(h)
        V = self.wv(h)

        d = self.projection_dim ** 0.5
        scores = torch.bmm(Q, K.transpose(1, 2)) / d
        sq = scores * scores
        attn = sq / (sq.sum(dim=-1, keepdim=True) + 1e-8)
        out = self.wo(torch.bmm(attn, V))

        pooled = out.mean(dim=1)
        h = self.fc1(pooled)
        h = h * h
        return self.fc2(h)

    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x)).squeeze(-1)

    def project_and_pos(self, x):
        """Client-side operation: project + add positional embeddings.

        Used for encrypted inference where the server receives
        projected vectors instead of raw hidden states.
        """
        with torch.no_grad():
            h = self.projector(x)
            positions = torch.arange(h.shape[1], device=h.device)
            h = h + self.pos_embed(positions)
        return h
