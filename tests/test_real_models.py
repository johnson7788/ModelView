"""Optional real-architecture acceptance checks.

Install the optional dependency with ``uv pip install transformers`` to run
these tests. They use official Hugging Face / PyTorch model classes with tiny
random weights and reduced hidden dimensions, but kept production layer depth:
BERT 12 encoder layers and T5 6 encoder + 6 decoder layers.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from backend.parsers.pytorch_parser import PyTorchGraphParser
from backend.parsers.pytorch_trace import collect_forward_trace
from backend.schemas.validation import validate_model_ir


ROOT = Path(__file__).resolve().parents[1]


def parse_model(model: nn.Module, name: str, inputs: tuple[torch.Tensor, ...]):
    return PyTorchGraphParser(
        model,
        model_id=f"real-{name}",
        name=name,
        version="v1",
        code_filename="optional-real-model.py",
        code_path=ROOT / "examples" / "pytorch_demo" / "model.py",
        example_inputs=inputs,
    ).build()


def test_official_bert_12_layer_encoder_acceptance():
    transformers = pytest.importorskip("transformers")
    config = transformers.BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=12,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        type_vocab_size=1,
    )
    model = transformers.BertModel(config).eval()
    inputs = (torch.randint(0, 100, (2, 8)),)
    ir = parse_model(model, "bert-12-layer", inputs)
    validate_model_ir(ir)
    assert ir.summary.total_parameters == sum(p.numel() for p in model.parameters()) == 108928
    layer_names = [
        node.name for node in ir.nodes
        if node.kind == "module"
        and node.name.startswith("encoder.layer.")
        and node.name.count(".") == 2
    ]
    assert len(layer_names) == 12
    assert any(node.kind == "module" and node.category == "attention" for node in ir.nodes)
    warnings = ir.metadata.get("warnings", [])
    assert warnings and warnings[0]["code"] in {"FX_TRACE_FAILED", "DYNAMIC_CONTROL_FLOW"}
    # This is the honest compatibility boundary: official HF BERT still falls
    # back to named_modules() because symbolic tracing hits Python control flow.
    assert ir.summary.edge_count == 0

    trace = collect_forward_trace(
        model,
        inputs,
        model_id="real-bert-12-layer",
        model_name="bert-12-layer",
        model_version="v1",
    )
    assert trace.status == "completed"
    assert trace.event_count >= 200
    assert any(event.outputs and event.outputs[0].stats is not None for event in trace.events)


def test_official_t5_6_plus_6_encoder_decoder_cross_attention_acceptance():
    transformers = pytest.importorskip("transformers")
    class TinyT5Wrapper(nn.Module):
        def __init__(self, backbone: nn.Module):
            super().__init__()
            self.model = backbone

        def forward(self, input_ids, decoder_input_ids):
            return self.model(
                input_ids=input_ids,
                decoder_input_ids=decoder_input_ids,
            ).logits

    config = transformers.T5Config(
        vocab_size=100,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=6,
        num_decoder_layers=6,
        num_heads=4,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
    )
    backbone = transformers.T5ForConditionalGeneration(config).eval()
    model = TinyT5Wrapper(backbone).eval()
    inputs = (torch.randint(0, 100, (2, 8)), torch.randint(0, 100, (2, 5)))
    ir = parse_model(model, "t5-6-6-layer", inputs)
    validate_model_ir(ir)
    assert ir.summary.total_parameters == sum(p.numel() for p in backbone.parameters())
    assert any(
        node.kind == "module" and node.name.startswith("model.decoder.block.0.layer.1")
        for node in ir.nodes
    ), "cross-attention module should survive the module-tree fallback"
    assert any("EncDecAttention" in node.name for node in ir.nodes)
    assert any("SelfAttention" in node.name for node in ir.nodes)
    assert ir.summary.module_count > 100

    trace = collect_forward_trace(
        model,
        inputs,
        model_id="real-t5-6-6-layer",
        model_name="t5-6-6-layer",
        model_version="v1",
    )
    assert trace.status == "completed"
    assert trace.event_count >= 200
    assert len(trace.attention) >= 1


def test_official_torchvision_resnet50_residual_graph_acceptance():
    torchvision = pytest.importorskip("torchvision")
    from torchvision.models import resnet50

    model = resnet50(weights=None).eval()
    inputs = (torch.randn(1, 3, 224, 224),)
    ir = parse_model(model, "resnet50", inputs)
    validate_model_ir(ir)
    assert ir.metadata.get("warnings") == []
    assert ir.summary.total_parameters == sum(p.numel() for p in model.parameters())
    assert ir.summary.total_parameters == 25557032
    assert ir.summary.edge_count == 160
    op_types = [node.op_type for node in ir.nodes]
    assert op_types.count("Conv2d") == 53
    assert op_types.count("BatchNorm2d") == 53
    assert op_types.count("Bottleneck") == 16
    assert op_types.count("add") == 16
    assert any(node.name.startswith("layer4") for node in ir.nodes)
    assert torchvision.__version__
