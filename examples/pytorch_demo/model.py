"""Small PyTorch model used by ModelView Studio's V0.2 acceptance example."""

import math

import torch
from torch import nn


class MiniAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = math.sqrt(dim)

    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.ReLU()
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

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return self.norm3(x)


class TinyTextModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, hidden_dim: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = EncoderBlock(d_model, hidden_dim)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        h = self.embedding(token_ids)
        h = self.encoder(h)
        return self.head(h)


def build_model(config=None):
    config = config or {}
    return TinyTextModel(
        vocab_size=int(config.get("vocab_size", 32)),
        d_model=int(config.get("d_model", 16)),
        hidden_dim=int(config.get("hidden_dim", 32)),
    )


def example_inputs(config=None):
    config = config or {}
    return (torch.randint(0, int(config.get("vocab_size", 32)), (2, 8)),)
