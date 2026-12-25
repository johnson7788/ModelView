"""Tiny vision-language model for ModelView Studio's architecture smoke."""

import math

import torch
from torch import nn


class VisionEncoder(nn.Module):
    def __init__(self, dim: int, patch_size: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, pixel_values):
        features = self.patch_embed(pixel_values)
        tokens = features.flatten(2).transpose(1, 2)
        return self.proj(self.norm(tokens))


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, token_ids):
        tokens = self.embedding(token_ids)
        return self.proj(self.norm(tokens))


class CrossModalAttentionFusion(nn.Module):
    """Let text tokens attend to image patch tokens with a tiny single-head block."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.text_norm = nn.LayerNorm(dim)
        self.image_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(dim)

    def forward(self, text_tokens, image_tokens):
        query = self.q_proj(self.text_norm(text_tokens))
        key = self.k_proj(self.image_norm(image_tokens))
        value = self.v_proj(self.image_norm(image_tokens))
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(self.dropout(weights), value)
        return self.out_proj(context)


class TinyMultimodalModel(nn.Module):
    def __init__(
        self,
        vocab_size: int = 48,
        dim: int = 16,
        num_classes: int = 4,
        patch_size: int = 4,
    ):
        super().__init__()
        self.vision_encoder = VisionEncoder(dim, patch_size)
        self.text_encoder = TextEncoder(vocab_size, dim)
        self.fusion = CrossModalAttentionFusion(dim)
        self.classifier = nn.Linear(dim * 2, num_classes)

    def forward(self, pixel_values, token_ids):
        image_tokens = self.vision_encoder(pixel_values)
        text_tokens = self.text_encoder(token_ids)
        fused = self.fusion(text_tokens, image_tokens)
        text_summary = fused.mean(dim=1)
        image_summary = image_tokens.mean(dim=1)
        return self.classifier(torch.cat([text_summary, image_summary], dim=-1))


def build_model(config=None):
    config = config or {}
    return TinyMultimodalModel(
        vocab_size=int(config.get("vocab_size", 48)),
        dim=int(config.get("dim", 16)),
        num_classes=int(config.get("num_classes", 4)),
        patch_size=int(config.get("patch_size", 4)),
    )


def example_inputs(config=None):
    config = config or {}
    image_size = int(config.get("image_size", 8))
    return (
        torch.randn(2, 3, image_size, image_size),
        torch.randint(0, int(config.get("vocab_size", 48)), (2, 6), dtype=torch.long),
    )
