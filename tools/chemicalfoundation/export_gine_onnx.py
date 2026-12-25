#!/usr/bin/env python3
"""Export ChemicalFoundation GINE retrieval checkpoints as inspectable ONNX.

The GINE checkpoints are pickled training artifacts, so they cannot be uploaded
to ModelView directly. This script wraps the structure encoder with a tensor-only
interface and exports a single-file ONNX graph that keeps the whole GINE path:
embedding -> two message-passing blocks -> pooling/readout -> normalized vector.

Usage (from the ModelView checkout):

    PYTHONPATH=.cf-export-deps \
    /Volumes/D/project/ChemicalFoundation/.venv/bin/python \
      tools/chemicalfoundation/export_gine_onnx.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_ROOT = Path("/Volumes/D/project/ChemicalFoundation")
DEFAULT_OUT = REPO_ROOT / "exports/chemicalfoundation/onnx"

FAMILIES = {
    "scale_gine_super": "GINE+SupCon",
    "scale_graph": "GINE 掩码预训练",
    "scale_gine_distill": "GINE 蒸馏",
    "scale_gine_bitpred": "GINE Morgan bit prediction",
    "scale_gine_hardpos": "GINE hard-positive",
    "scale_gine_threshold": "GINE threshold InfoNCE",
}

INPUT_NAMES = ["atom_type", "atom_features", "edge_index", "bond_type", "bond_features"]
OUTPUT_NAMES = ["mol_embedding", "atom_embeddings", "atom_logits", "bond_logits"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GINEExportWrapper(nn.Module):
    """Tensor-only ingress around MolecularGraphEncoder.forward(BatchGraphs)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        atom_type: torch.Tensor,
        atom_features: torch.Tensor,
        edge_index: torch.Tensor,
        bond_type: torch.Tensor,
        bond_features: torch.Tensor,
    ):
        from chemretrieval.encoders.graph import BatchGraphs

        node_count = atom_type.shape[0]
        batch = torch.zeros(node_count, dtype=torch.long, device=atom_type.device)
        graph_batch = BatchGraphs(
            atom_type=atom_type,
            atom_features=atom_features,
            edge_index=edge_index,
            bond_type=bond_type,
            bond_features=bond_features,
            bond_index=torch.zeros(
                edge_index.shape[1], dtype=torch.long, device=atom_type.device
            ),
            batch=batch,
            num_graphs=1,
            smiles=[""],
        )
        outputs = self.model(graph_batch)
        return (
            outputs["mol_embedding"],
            outputs["atom_embeddings"],
            outputs["atom_logits"],
            outputs["bond_logits"],
        )


def export_one(checkpoint: Path, family: str, output_dir: Path) -> dict:
    from torch.export import Dim

    from chemretrieval.encoders.graph import (
        GraphEncoderConfig,
        GraphFeaturizer,
        MolecularGraphEncoder,
        collate_graphs,
    )

    checkpoint = checkpoint.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{checkpoint.stem}.onnx"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = GraphEncoderConfig(**payload["model_config"])
    model = MolecularGraphEncoder(config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    wrapper = GINEExportWrapper(model).eval()

    sample = collate_graphs([GraphFeaturizer().featurize_smiles("CCO")])
    example = (
        sample.atom_type,
        sample.atom_features,
        sample.edge_index,
        sample.bond_type,
        sample.bond_features,
    )
    num_atoms = Dim("num_atoms", min=1, max=4096)
    num_edges = Dim("num_edges", min=0, max=16384)
    torch.onnx.export(
        wrapper,
        example,
        target,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        opset_version=18,
        dynamo=True,
        dynamic_shapes=(
            {0: num_atoms},
            {0: num_atoms},
            {1: num_edges},
            {0: num_edges},
            {0: num_edges},
        ),
        external_data=False,
        do_constant_folding=True,
    )

    exported = onnx.load(target)
    onnx.checker.check_model(exported, full_check=True)
    onnx.helper.set_model_props(
        exported,
        {
            "source_checkpoint": str(checkpoint),
            "source_family": family,
            "architecture": "MolecularGraphEncoder",
            "gate": "ModelView GINEExportWrapper",
        },
    )
    exported.graph.name = checkpoint.stem
    onnx.save(exported, target)

    parameter_count = sum(int(value.numel()) for value in payload["state_dict"].values())
    record = {
        "family": family,
        "family_label": FAMILIES[family],
        "checkpoint": str(checkpoint),
        "onnx": str(target.relative_to(REPO_ROOT)),
        "onnx_sha256": sha256(target),
        "source_sha256": sha256(checkpoint),
        "output_bytes": target.stat().st_size,
        "model_class": str(payload.get("model_class", "MolecularGraphEncoder")),
        "model_config": config.to_dict(),
        "parameter_count": parameter_count,
        "opset": 18,
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "input_shapes": {
            "atom_type": ["num_atoms"],
            "atom_features": ["num_atoms", 27],
            "edge_index": [2, "num_edges"],
            "bond_type": ["num_edges"],
            "bond_features": ["num_edges", 9],
        },
        "output_shapes": {
            "mol_embedding": [1, config.hidden_dim],
            "atom_embeddings": ["num_atoms", config.hidden_dim],
            "atom_logits": ["num_atoms", 12],
            "bond_logits": ["num_edges", 6],
        },
        "notes": "single molecule (num_graphs=1); eval mode; model weights are embedded in the .onnx",
    }
    print(f"wrote {target.relative_to(REPO_ROOT)} ({target.stat().st_size:,} bytes)")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--family",
        action="append",
        choices=sorted(FAMILIES),
        help="default: every GINE family",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.source_root / "src"))
    families = args.family or list(FAMILIES)
    records: list[dict] = []
    for family in families:
        for checkpoint in sorted((args.source_root / "artifacts" / family).glob("*.pt")):
            records.append(export_one(checkpoint, family, args.out / family))

    manifest = {
        "schema": 1,
        "generated_by": "tools/chemicalfoundation/export_gine_onnx.py",
        "source_root": str(args.source_root),
        "note": "Each .onnx is single-file (external_data=False), opset 18, and represents one molecular graph per inference.",
        "models": records,
    }
    manifest_path = args.out.parent / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {manifest_path.relative_to(REPO_ROOT)} ({len(records)} models)")


if __name__ == "__main__":
    main()
