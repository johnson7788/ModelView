from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from backend.parsers.pytorch_parser import PyTorchGraphParser
from backend.schemas.validation import validate_model_ir


ROOT = Path(__file__).resolve().parents[1]


def build_example_ir(folder: str):
    directory = ROOT / "examples" / folder
    path = directory / "model.py"
    spec = importlib.util.spec_from_file_location(f"modelview_test_{folder}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = json.loads((directory / "config.json").read_text())
    return PyTorchGraphParser(
        module.build_model(config),
        model_id=folder,
        name=folder,
        version="v1",
        code_filename="model.py",
        code_path=path,
        example_inputs=module.example_inputs(config),
    ).build()


def test_moe_example_traces_topk_routing_and_all_experts():
    ir = build_example_ir("moe_demo")
    validate_model_ir(ir)
    assert ir.metadata["trace_status"] == "fx"
    assert ir.metadata["warnings"] == []
    assert ir.summary.node_count == 47
    assert ir.summary.module_count == 7
    assert ir.summary.edge_count == 66
    assert ir.summary.parameter_count == 20
    assert ir.summary.total_parameters == 5408
    assert ir.summary.input_count == 1

    moe = next(node for node in ir.nodes if node.name == "moe")
    child_names = {node.name for node in ir.nodes if node.parent_id == moe.id}
    assert {"moe.router", "moe.experts"}.issubset(child_names)
    assert any(node.name == "moe.router.gate" for node in ir.nodes)
    expert_nodes = [
        node for node in ir.nodes if node.name.startswith("moe.experts.") and node.parent_id is not None
    ]
    assert sum(node.name.count(".") == 2 for node in expert_nodes) == 4
    assert any(node.op_type == "topk" for node in ir.nodes)
    assert any(node.op_type == "where" for node in ir.nodes)


def test_multimodal_example_has_two_inputs_and_cross_attention_fusion():
    ir = build_example_ir("multimodal_demo")
    validate_model_ir(ir)
    assert ir.metadata["trace_status"] == "fx"
    assert ir.metadata["warnings"] == []
    assert ir.summary.node_count == 24
    assert ir.summary.module_count == 3
    assert ir.summary.edge_count == 28
    assert ir.summary.parameter_count == 25
    assert ir.summary.total_parameters == 3444
    assert ir.summary.input_count == 2
    assert {tensor.name: tensor.shape for tensor in ir.inputs} == {
        "pixel_values": [2, 3, 8, 8],
        "token_ids": [2, 6],
    }
    assert ir.inputs[0].dtype == "float32"
    assert ir.inputs[1].dtype == "int64"
    assert ir.outputs[0].shape == [2, 4]
    fusion = next(node for node in ir.nodes if node.name == "fusion")
    assert fusion.category == "attention"
    assert any(node.name == "fusion.q_proj" for node in ir.nodes)
    assert any(node.name == "vision_encoder.patch_embed" for node in ir.nodes)


def test_compare_demo_v2_contains_the_documented_known_changes():
    ir = build_example_ir("compare_demo_v2")
    validate_model_ir(ir)
    assert ir.metadata["warnings"] == []
    assert ir.summary.node_count == 19
    assert ir.summary.module_count == 3
    assert ir.summary.edge_count == 24
    assert ir.summary.parameter_count == 21
    assert ir.summary.total_parameters == 3864
    assert ir.inputs[0].shape == [2, 10]
    assert ir.outputs[0].shape == [2, 10, 40]
    names = {node.name for node in ir.nodes}
    assert "encoder.attention.k_proj" not in names
    assert "encoder.post_norm" in names
    assert "classifier" in names and "head" not in names
    activation = next(node for node in ir.nodes if node.name == "encoder.feed_forward.activation")
    assert activation.op_type == "GELU"
