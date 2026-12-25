"""Tiny action-conditioned JEPA world-model demo for ModelView Studio.

The example learns to predict the latent representation of the next
observation. The context encoder sees the current observation, the frozen EMA
target encoder sees the next observation, and the predictor produces the
predicted next latent from context tokens plus an action embedding.
Training-only EMA updates are kept on the module API; inference is what gets
traced by ModelView.
"""

import copy

import torch
from torch import nn


class JEPAEncoder(nn.Module):
    """Patchify an RGB observation and project the patches to latent tokens."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, num_patches: int):
        super().__init__()
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, pixels):
        patches = self.patch_embed(pixels)
        tokens = patches.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embedding
        return self.proj(self.patch_norm(tokens))


class JEPAPredictorBlock(nn.Module):
    """Action-conditioned predictor in latent space (never decodes pixels)."""

    def __init__(self, embed_dim: int, num_actions: int, hidden_dim: int):
        super().__init__()
        self.context_norm = nn.LayerNorm(embed_dim)
        self.action_embedding = nn.Embedding(num_actions, embed_dim)
        self.context_proj = nn.Linear(embed_dim, embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, context_tokens, actions):
        action = self.action_embedding(actions).unsqueeze(1)
        conditioned = self.context_norm(context_tokens) + action
        projected = self.context_proj(conditioned)
        predicted = projected + self.ffn(projected)
        return self.out_norm(predicted)


class JEPAWorldModel(nn.Module):
    """An action-conditioned latent world model with an EMA target encoder."""

    def __init__(
        self,
        image_size: int = 8,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 16,
        num_actions: int = 4,
        predictor_hidden_dim: int = 32,
    ):
        super().__init__()
        self.context_encoder = JEPAEncoder(
            in_channels,
            embed_dim,
            patch_size,
            (image_size // patch_size) ** 2,
        )
        # The target encoder is an EMA copy of the context encoder. Its
        # parameters are frozen; update_target_encoder() is a training step,
        # not part of this model's inference graph.
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.predictor = JEPAPredictorBlock(embed_dim, num_actions, predictor_hidden_dim)
        self.ema_momentum = 0.996

    @torch.no_grad()
    def update_target_encoder(self, momentum: float | None = None):
        decay = self.ema_momentum if momentum is None else momentum
        for online, target in zip(
            self.context_encoder.parameters(),
            self.target_encoder.parameters(),
            strict=True,
        ):
            target.mul_(decay).add_(online, alpha=1.0 - decay)

    def forward(self, context_pixels, target_pixels, actions):
        context_tokens = self.context_encoder(context_pixels)
        predicted_tokens = self.predictor(context_tokens, actions)
        with torch.no_grad():
            target_tokens = self.target_encoder(target_pixels)
        return predicted_tokens, target_tokens


def build_model(config=None):
    config = config or {}
    return JEPAWorldModel(
        image_size=int(config.get("image_size", 8)),
        patch_size=int(config.get("patch_size", 4)),
        in_channels=int(config.get("in_channels", 3)),
        embed_dim=int(config.get("embed_dim", 16)),
        num_actions=int(config.get("num_actions", 4)),
        predictor_hidden_dim=int(config.get("predictor_hidden_dim", 32)),
    )


def example_inputs(config=None):
    config = config or {}
    image_size = int(config.get("image_size", 8))
    channels = int(config.get("in_channels", 3))
    session = torch.Generator().manual_seed(2025)
    return (
        torch.randn(2, channels, image_size, image_size, generator=session),
        torch.randn(2, channels, image_size, image_size, generator=session),
        torch.randint(0, int(config.get("num_actions", 4)), (2,), dtype=torch.long),
    )
