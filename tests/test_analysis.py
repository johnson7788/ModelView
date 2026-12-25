from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn

from backend.parsers.pytorch_analysis import estimate_flops
from backend.parsers.pytorch_parser import PyTorchGraphParser
from backend.parsers.pytorch_trace import collect_forward_trace


ROOT = Path(__file__).resolve().parents[1]


def load_example(folder: str):
    directory = ROOT / "examples" / folder
    path = directory / "model.py"
    name = f"modelview_analysis_test_{folder}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    config = json.loads((directory / "config.json").read_text())
    return module, config, path


def trace_example(folder: str):
    module, config, path = load_example(folder)
    model = module.build_model(config)
    inputs = module.example_inputs(config)
    ir = PyTorchGraphParser(
        model,
        model_id=folder,
        name=folder,
        version="v1",
        code_filename="model.py",
        code_path=path,
        example_inputs=inputs,
    ).build()
    trace = collect_forward_trace(
        model,
        inputs,
        model_id=folder,
        model_name=folder,
        model_version="v1",
    )
    return ir, trace


class SharedWeightModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 4, bias=False)
        self.decoder = self.encoder  # exact alias: must not be counted twice

    def forward(self, x):
        return self.encoder(x) + self.decoder(x)


def test_shared_parameters_are_counted_once_and_trainable_is_real():
    model = SharedWeightModel()
    trace = collect_forward_trace(
        model,
        (torch.randn(2, 4),),
        model_id="shared",
        model_name="shared",
        model_version="v1",
    )
    summary = trace.parameter_summary
    assert summary is not None
    assert summary.total == 16
    assert summary.trainable == 16
    assert summary.frozen == 0
    assert summary.unique_tensors == 1
    assert summary.shared_aliases == 1
    assert sum(p.numel() for p in model.parameters()) == summary.total

    model.decoder.weight.requires_grad_(False)
    model.encoder.weight.requires_grad_(False)
    frozen = collect_forward_trace(
        model,
        (torch.randn(2, 4),),
        model_id="shared-frozen",
        model_name="shared",
        model_version="v1",
    )
    assert frozen.parameter_summary is not None
    assert frozen.parameter_summary.trainable == 0
    assert frozen.parameter_summary.frozen == 16


def test_attention_weights_capture_all_heads_and_activations_have_stats():
    ir, trace = trace_example("attention_demo")
    assert trace.status == "completed"
    assert trace.parameter_summary is not None
    assert trace.parameter_summary.total == 3280
    assert trace.parameter_summary.trainable == 3280
    assert len(trace.attention) == 1
    attention = trace.attention[0]
    assert attention.module_path == "block.attention"
    assert attention.node_id == "py:mod:block.attention"
    assert attention.num_heads == 4
    assert attention.query_length == 8
    assert attention.key_length == 8
    assert len(attention.heads) == 4
    for head in attention.heads:
        assert len(head.values) == 8
        assert all(len(row) == 8 for row in head.values)
        assert all(abs(sum(row) - 1.0) < 0.01 for row in head.values)
    assert any(node.name == "block.attention" and node.category == "attention" for node in ir.nodes)
    assert any(node.name == "block" and node.category == "block" for node in ir.nodes)

    embedding = next(event for event in trace.events if event.module_path == "embedding")
    stats = embedding.outputs[0].stats
    assert stats is not None
    assert stats.mean is not None and stats.std is not None
    assert stats.min is not None and stats.max is not None
    assert len(stats.sample) == 24
    assert len(stats.sample[:16]) == 16  # first embedding vector (dim=16)
    assert trace.events[0].outputs[0].numel == 256


def test_attention_lacking_probability_output_is_marked_unavailable_in_frontend_data():
    _ir, trace = trace_example("pytorch_demo")
    assert trace.attention == []
    attention_nodes = [
        node for node in _ir.nodes if node.category == "attention" and node.kind == "module"
    ]
    assert attention_nodes, "attention candidates should exist for explicit unavailable annotation"
    assert all(capture.node_id != attention_nodes[0].id for capture in trace.attention)


def test_flops_estimate_records_input_shapes_formula_and_uncovered_ops():
    ir, trace = trace_example("pytorch_demo")
    estimate = estimate_flops(trace, ir)
    assert estimate is not None
    assert estimate.method == "module_hooks_v1"
    assert estimate.input_shapes == [[2, 8]]
    assert estimate.estimated_flops == 87808
    assert estimate.estimated_macs == 43904
    assert estimate.covered_events == 12
    assert "matmul ×2" in estimate.uncovered_fx_ops
    assert "softmax ×1" in estimate.uncovered_fx_ops
    assert "bias 加法" in estimate.notes
    assert estimate.layers
    assert all(layer.flops >= 0 and layer.formula for layer in estimate.layers)

    attention_ir, attention_trace = trace_example("attention_demo")
    attention_estimate = estimate_flops(attention_trace, attention_ir)
    assert attention_estimate is not None
    assert "block.attention (MultiheadAttention)" in attention_estimate.uncovered_containers
    assert attention_estimate.estimated_flops > 0
