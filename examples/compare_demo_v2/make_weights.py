"""Create deterministic Safetensors weights for the V0.7 comparison fixture."""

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
    torch.manual_seed(47)
    model = build_model(config)
    tensors = {name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()}
    save_file(tensors, str(root / "weights.safetensors"), metadata={"format": "pt"})
    print(f"wrote {root / 'weights.safetensors'}")


if __name__ == "__main__":
    main()
