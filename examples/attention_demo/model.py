"""Tiny multi-head attention model used to verify V0.6 attention analysis."""

import torch
from torch import nn


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim,
            num_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.out_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        normed = self.norm(x)
        attended, attention_weights = self.attention(
            normed,
            normed,
            normed,
            need_weights=True,
            average_attn_weights=False,
        )
        x = self.out_norm(x + attended)
        return self.ffn(x) + x


class TinyAttentionModel(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 16, num_heads: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.block = SelfAttentionBlock(dim, num_heads)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, token_ids):
        hidden = self.embedding(token_ids)
        hidden = self.block(hidden)
        return self.head(hidden)


def build_model(config=None):
    config = config or {}
    return TinyAttentionModel(
        vocab_size=int(config.get("vocab_size", 32)),
        dim=int(config.get("dim", 16)),
        num_heads=int(config.get("num_heads", 4)),
    )


def example_inputs(config=None):
    config = config or {}
    return (
        torch.randint(0, int(config.get("vocab_size", 32)), (2, 8), dtype=torch.long),
    )
