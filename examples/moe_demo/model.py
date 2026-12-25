"""Tiny sparse mixture-of-experts model for ModelView Studio's architecture smoke."""

import torch
from torch import nn


class Expert(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.activation(self.fc1(x)))


class TopKRouter(nn.Module):
    """Project hidden states to per-expert logits and keep the top-k routes."""

    def __init__(self, dim: int, num_experts: int, top_k: int):
        super().__init__()
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.top_k = top_k

    def forward(self, hidden_states):
        logits = self.gate(hidden_states)
        probabilities = torch.softmax(logits, dim=-1)
        top_values, top_indices = torch.topk(probabilities, self.top_k, dim=-1)
        normalized = top_values / top_values.sum(dim=-1, keepdim=True)
        return normalized, top_indices


class SparseMoEBlock(nn.Module):
    def __init__(self, dim: int, num_experts: int, top_k: int, expert_hidden_dim: int):
        super().__init__()
        self.router = TopKRouter(dim, num_experts, top_k)
        self.experts = nn.ModuleList(
            [Expert(dim, expert_hidden_dim) for _ in range(num_experts)]
        )

    def forward(self, x):
        top_probs, top_indices = self.router(x)
        combined = torch.zeros_like(x)
        for index, expert in enumerate(self.experts):
            gate = torch.where(
                top_indices == index,
                top_probs,
                torch.zeros_like(top_probs),
            ).sum(dim=-1, keepdim=True)
            combined = combined + expert(x) * gate
        return combined


class TinyMoELanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        d_model: int = 16,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden_dim: int = 32,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.moe = SparseMoEBlock(d_model, num_experts, top_k, expert_hidden_dim)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        hidden = self.embedding(token_ids)
        mixture = self.moe(hidden)
        return self.head(hidden + mixture)


def build_model(config=None):
    config = config or {}
    return TinyMoELanguageModel(
        vocab_size=int(config.get("vocab_size", 32)),
        d_model=int(config.get("d_model", 16)),
        num_experts=int(config.get("num_experts", 4)),
        top_k=int(config.get("top_k", 2)),
        expert_hidden_dim=int(config.get("expert_hidden_dim", 32)),
    )


def example_inputs(config=None):
    config = config or {}
    return (
        torch.randint(
            0,
            int(config.get("vocab_size", 32)),
            (2, 6),
            dtype=torch.long,
        ),
    )
