#!/usr/bin/env python3
"""Export the six ChemRetrievalFM checkpoints as full multi-branch ONNX graphs.

Unlike the GINE-only checkpoints, ChemRetrievalFM contains a structure tower,
text encoder, image encoder, attribute head and reaction-context encoder with a
shared fusion trunk. The wrapper exposes each branch as a named ONNX output.

Usage (from the ModelView checkout):

    PYTHONPATH=.cf-export-deps \
    /Volumes/D/project/ChemicalFoundation/.venv/bin/python \
      tools/chemicalfoundation/export_chemretrieval_fm_onnx.py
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
MANIFEST = REPO_ROOT / "exports/chemicalfoundation/export_manifest.json"

INPUT_NAMES = [
    "atom_type",
    "atom_features",
    "edge_index",
    "bond_type",
    "bond_features",
    "images",
    "text_features",
    "reactant_embedding",
    "condition_features",
]
OUTPUT_NAMES = [
    "structure_embedding",
    "mol_embedding",
    "atom_embeddings",
    "atom_logits",
    "bond_logits",
    "image_embedding",
    "text_embedding",
    "attribute_logits",
    "reaction_embedding",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class UnifiedExportWrapper(nn.Module):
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
        images: torch.Tensor,
        text_features: torch.Tensor,
        reactant_embedding: torch.Tensor,
        condition_features: torch.Tensor,
    ):
        from chemretrieval.encoders.graph import BatchGraphs

        graph_batch = BatchGraphs(
            atom_type=atom_type,
            atom_features=atom_features,
            edge_index=edge_index,
            bond_type=bond_type,
            bond_features=bond_features,
            bond_index=torch.zeros(edge_index.shape[1], dtype=torch.long),
            batch=torch.zeros(atom_type.shape[0], dtype=torch.long),
            num_graphs=1,
            smiles=[""],
        )
        structure, graph_out = self.model.encode_structure_with_graph(graph_batch, None)
        image = self.model.encode_image(images)
        text = self.model.encode_text(text_features)
        attributes = self.model.predict_attributes(structure)
        reactant_batch = torch.zeros(reactant_embedding.shape[0], dtype=torch.long)
        reaction = self.model.encode_contexts(
            reactant_embedding, reactant_batch, condition_features
        )
        return (
            structure,
            graph_out["mol_embedding"],
            graph_out["atom_embeddings"],
            graph_out["atom_logits"],
            graph_out["bond_logits"],
            image,
            text,
            attributes,
            reaction,
        )


def export_one(checkpoint: Path, output_dir: Path) -> dict:
    from torch.export import Dim

    from chemretrieval.encoders.graph import GraphFeaturizer, collate_graphs
    from chemretrieval.training.unified import load_unified_checkpoint

    checkpoint = checkpoint.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{checkpoint.stem}.onnx"
    model, payload = load_unified_checkpoint(checkpoint)
    model.eval()
    wrapper = UnifiedExportWrapper(model).eval()
    graph = collate_graphs([GraphFeaturizer().featurize_smiles("CCO")])
    example = (
        graph.atom_type,
        graph.atom_features,
        graph.edge_index,
        graph.bond_type,
        graph.bond_features,
        torch.zeros(1, 1, 64, 64),
        torch.zeros(1, 512),
        torch.zeros(1, model.embedding_dim),
        torch.zeros(1, 512),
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
            None,
            None,
            None,
            None,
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
            "source_family": "chemretrieval_fm",
            "architecture": "ChemRetrievalFM",
            "gate": "ModelView UnifiedExportWrapper",
        },
    )
    exported.graph.name = checkpoint.stem
    onnx.save(exported, target)
    record = {
        "family": "chemretrieval_fm",
        "family_label": "ChemRetrievalFM 统一模型",
        "checkpoint": str(checkpoint),
        "onnx": str(target.relative_to(REPO_ROOT)),
        "onnx_sha256": sha256(target),
        "source_sha256": sha256(checkpoint),
        "output_bytes": target.stat().st_size,
        "model_class": "ChemRetrievalFM",
        "structure_model_config": payload["structure_model_config"],
        "multimodal_config": payload["multimodal_config"],
        "attr_dim": payload["attr_dim"],
        "parameter_count": sum(int(v.numel()) for v in payload["state_dict"].values()),
        "opset": 18,
        "input_names": INPUT_NAMES,
        "output_names": OUTPUT_NAMES,
        "input_shapes": {
            "atom_type": ["num_atoms"],
            "atom_features": ["num_atoms", 27],
            "edge_index": [2, "num_edges"],
            "bond_type": ["num_edges"],
            "bond_features": ["num_edges", 9],
            "images": [1, 1, 64, 64],
            "text_features": [1, 512],
            "reactant_embedding": [1, model.embedding_dim],
            "condition_features": [1, 512],
        },
        "output_shapes": {
            "structure_embedding": [1, model.embedding_dim],
            "mol_embedding": [1, model.structure_encoder.config.hidden_dim],
            "atom_embeddings": ["num_atoms", model.structure_encoder.config.hidden_dim],
            "atom_logits": ["num_atoms", 12],
            "bond_logits": ["num_edges", 6],
            "image_embedding": [1, model.embedding_dim],
            "text_embedding": [1, model.embedding_dim],
            "attribute_logits": [1, payload["attr_dim"]],
            "reaction_embedding": [1, model.embedding_dim],
        },
        "notes": (
            "single graph (num_graphs=1); images/text/reaction batch fixed to 1; "
            "all five task branches are exposed with shared-trunk weights embedded"
        ),
    }
    print(f"wrote {target.relative_to(REPO_ROOT)} ({target.stat().st_size:,} bytes)")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root / "src"))
    records = [
        export_one(checkpoint, args.out / "chemretrieval_fm")
        for checkpoint in sorted(
            (args.source_root / "artifacts" / "chemretrieval_fm").glob("*.pt")
        )
    ]
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"schema": 1}
    manifest.setdefault("models", [])
    manifest["models"] = [
        item for item in manifest["models"] if item["family"] != "chemretrieval_fm"
    ] + records
    manifest["generated_by"] = "tools/chemicalfoundation/export_*_onnx.py"
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO_ROOT)} ({len(manifest['models'])} models)")


if __name__ == "__main__":
    main()
