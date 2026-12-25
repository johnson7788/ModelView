"""Create deterministic Safetensors weights for the tiny JEPA world-model demo."""

from pathlib import Path
import json
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from model import build_model


def main() -> None:
    root = Path(__file__).parent
    config = json.loads((root / "config.json").read_text())
    torch.manual_seed(25)
    model = build_model(config)
    # Give the EMA target a small perturbation, matching a model after a few
    # training updates rather than a freshly copied pair.
    with torch.no_grad():
        for target in model.target_encoder.parameters():
            target.add_(torch.randn_like(target) * 0.015)
    tensors = {name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()}
    save_file(tensors, str(root / "weights.safetensors"), metadata={"format": "pt"})
    print(f"wrote {root / 'weights.safetensors'}")


if __name__ == "__main__":
    main()
