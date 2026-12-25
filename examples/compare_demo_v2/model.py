"""Known-change V0.7 comparison fixture derived from TinyTextModel.

Deliberate changes vs examples/pytorch_demo:
- hidden_dim 32 -> 48
- vocab_size 32 -> 40 and example sequence 8 -> 10
- ReLU -> GELU
- k_proj removed (k reuses q)
- attention / feed-forward order swapped
- post_norm LayerNorm added after norm3
- output head renamed to classifier
"""

import math

import torch
from torch import nn


class MiniAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = math.sqrt(dim)

    def forward(self, x):
        q = self.q_proj(x)
        k = q
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = MiniAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(dim, hidden_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.feed_forward(self.norm1(x))
        x = x + self.attention(self.norm2(x))
        return self.post_norm(self.norm3(x))


class TinyTextModelV2(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, hidden_dim: int = 48):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = EncoderBlock(d_model, hidden_dim)
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        h = self.embedding(token_ids)
        h = self.encoder(h)
        return self.classifier(h)


def build_model(config=None):
    config = config or {}
    return TinyTextModelV2(
        vocab_size=int(config.get("vocab_size", 40)),
        d_model=int(config.get("d_model", 16)),
        hidden_dim=int(config.get("hidden_dim", 48)),
    )


def example_inputs(config=None):
    config = config or {}
    return (torch.randint(0, int(config.get("vocab_size", 40)), (2, 10)),)
