from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn

from backend.parsers.pytorch_parser import PyTorchGraphParser
from backend.schemas.validation import validate_model_ir


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "examples" / "pytorch_demo"


def load_demo_module():
    path = DEMO_DIR / "model.py"
    spec = importlib.util.spec_from_file_location("modelview_demo_test_model", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["modelview_demo_test_model"] = module
    spec.loader.exec_module(module)
    return module


def build_demo_ir():
    module = load_demo_module()
    config = json.loads((DEMO_DIR / "config.json").read_text())
    model = module.build_model(config)
    return PyTorchGraphParser(
        model,
        model_id="pytorch-demo",
        name="TinyTextModel",
        version="v1",
        code_filename="model.py",
        code_path=DEMO_DIR / "model.py",
        example_inputs=module.example_inputs(config),
    ).build()


def by_name(ir, name):
    return next(node for node in ir.nodes if node.name == name)


def test_pytorch_fx_parser_keeps_hierarchy_source_and_parameters():
    ir = build_demo_ir()
    validate_model_ir(ir)

    assert ir.framework == "pytorch"
    assert ir.summary.node_count == 19
    assert ir.summary.module_count == 3
    assert ir.summary.edge_count == 24
    assert ir.summary.parameter_count == 21
    assert ir.summary.total_parameters == 3312
    assert ir.metadata["trace_status"] == "fx"
    assert ir.metadata["shape_status"] == "example_inputs"
    assert ir.metadata["warnings"] == []

    encoder = by_name(ir, "encoder")
    assert encoder.kind == "module"
    assert encoder.category == "block"
    child_by_id = {node.id: node for node in ir.nodes}
    assert "encoder.attention" in [child_by_id[child_id].name for child_id in encoder.children]
    attention = by_name(ir, "encoder.attention")
    assert attention.kind == "module"
    assert attention.source["file"] == "model.py"
    assert attention.source["symbol"] == "MiniAttention"
    assert {child_by_id[child_id].name for child_id in attention.children} >= {
        "encoder.attention.q_proj",
        "encoder.attention.k_proj",
        "encoder.attention.v_proj",
        "encoder.attention.out_proj",
    }
    assert by_name(ir, "encoder.attention.q_proj").category == "linear"
    assert by_name(ir, "embedding").category == "embedding"
    assert by_name(ir, "softmax").category == "activation"
    assert by_name(ir, "softmax").source["line"] == 23
    assert by_name(ir, "encoder.attention.q_proj").source["line"] == 19

    assert ir.inputs[0].shape == [2, 8]
    assert ir.inputs[0].dtype == "int64"
    assert ir.outputs[0].shape == [2, 8, 32]
    assert encoder.parameters.total == 2256
    assert attention.parameters.total == 1088
    assert by_name(ir, "encoder.attention.q_proj").parameters.total == 272
    assert by_name(ir, "encoder.attention.q_proj").parameters.trainable == 272
    assert any(edge.source == "py:io:input:token_ids" for edge in ir.edges)


class FallbackBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.second = nn.Linear(4, 4)

    def forward(self, x):
        return self.second(self.first(x))


class DynamicControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = FallbackBlock()

    def forward(self, x):
        if x.sum() > 0:
            return self.block(x)
        return x


class UnknownOpModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)

    def forward(self, x):
        return self.proj(torch.acos(x))


def test_pytorch_fx_failure_falls_back_to_module_tree_with_warning():
    ir = PyTorchGraphParser(
        DynamicControl().eval(),
        model_id="fallback-demo",
        name="DynamicControl",
        version="v1",
        code_filename="test_pytorch_parser.py",
        code_path=Path(__file__),
    ).build()
    validate_model_ir(ir)
    assert ir.metadata["trace_status"] == "tree_fallback"
    assert ir.summary.edge_count == 0
    assert by_name(ir, "block").kind == "module"
    assert by_name(ir, "block.first").kind == "op"
    warning_codes = {warning["code"] for warning in ir.metadata["warnings"]}
    assert "DYNAMIC_CONTROL_FLOW" in warning_codes or "FX_TRACE_FAILED" in warning_codes


def test_pytorch_unknown_fx_operator_is_kept_and_marked():
    ir = PyTorchGraphParser(
        UnknownOpModel().eval(),
        model_id="unknown-op",
        name="UnknownOpModel",
        version="v1",
        code_filename="test_pytorch_parser.py",
        code_path=Path(__file__),
        example_inputs=(torch.randn(2, 4),),
    ).build()
    validate_model_ir(ir)
    acos = by_name(ir, "acos")
    assert acos.category == "other"
    assert any(warning["code"] == "UNSUPPORTED_FX_OP" for warning in ir.metadata["warnings"])
    assert by_name(ir, "proj").category == "linear"


def upload_pytorch(client, *, include_config=True, weights_name="weights.safetensors"):
    files = {
        "code": ("model.py", (DEMO_DIR / "model.py").read_bytes(), "text/x-python"),
    }
    if include_config:
        files["config"] = (
            "config.json",
            (DEMO_DIR / "config.json").read_bytes(),
            "application/json",
        )
    if weights_name:
        files["weights"] = (
            weights_name,
            (DEMO_DIR / weights_name).read_bytes(),
            "application/octet-stream",
        )
    return client.post(
        "/api/models/pytorch",
        data={"name": "Tiny PyTorch", "version": "v1"},
        files=files,
    )


def test_pytorch_upload_parse_source_and_safetensors_lifecycle(client):
    uploaded = upload_pytorch(client)
    assert uploaded.status_code == 201, uploaded.text
    record = uploaded.json()
    model_id = record["id"]
    assert record["format"] == "pytorch"
    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "code",
        "config",
        "weights",
    ]

    model_dir = client.app.state.settings.models_dir / model_id
    assert (model_dir / "model.py").is_file()
    assert (model_dir / "config.json").is_file()
    assert (model_dir / "weights.safetensors").is_file()

    parse = client.post(f"/api/models/{model_id}/parse")
    assert parse.status_code == 202
    parsed = client.get(f"/api/models/{model_id}").json()
    assert parsed["parse_status"] == "parsed", parsed
    assert parsed["summary"]["node_count"] == 19
    ir_response = client.get(f"/api/models/{model_id}/ir")
    ir = ir_response.json()
    assert ir["framework"] == "pytorch"
    assert ir["metadata"]["trace_status"] == "fx"
    assert ir["metadata"]["weights_loaded"] is True

    source = client.get(f"/api/models/{model_id}/source")
    assert source.status_code == 200
    assert source.json()["files"][0]["path"] == "model.py"
    assert "class MiniAttention" in source.json()["files"][0]["content"]


def test_pytorch_pt_weights_and_versions_open_by_record(client, tmp_path):
    from safetensors.torch import load_file

    original = load_file(str(DEMO_DIR / "weights.safetensors"))
    py_weights = tmp_path / "demo_weights.pt"
    torch.save(original, py_weights)

    code = (DEMO_DIR / "model.py").read_bytes()
    config = (DEMO_DIR / "config.json").read_bytes()
    first = client.post(
        "/api/models/pytorch",
        data={"name": "Versioned PyTorch", "version": "v1"},
        files={
            "code": ("model.py", code, "text/x-python"),
            "config": ("config.json", config, "application/json"),
            "weights": ("weights.pt", py_weights.read_bytes(), "application/octet-stream"),
        },
    )
    assert first.status_code == 201, first.text
    first_record = first.json()
    assert first_record["artifacts"][-1]["role"] == "weights"
    assert first_record["artifacts"][-1]["filename"] == "weights.pt"
    assert client.post(f"/api/models/{first_record['id']}/parse").status_code == 202
    assert client.get(f"/api/models/{first_record['id']}").json()["parse_status"] == "parsed"
    assert (
        client.get(f"/api/models/{first_record['id']}/ir").json()["metadata"]["weights_loaded"]
        is True
    )

    second = client.post(
        "/api/models/pytorch",
        data={"name": "Versioned PyTorch", "version": "v2"},
        files={"code": ("model.py", code, "text/x-python")},
    )
    assert second.status_code == 201
    listed = client.get("/api/models").json()["items"]
    assert {item["version"] for item in listed} == {"v1", "v2"}


def test_weights_only_upload_prompts_for_architecture(client):
    response = client.post(
        "/api/models/pytorch",
        data={"name": "Weights Only", "version": "v1"},
        files={"weights": ("weights.safetensors", b"not even needed", "application/octet-stream")},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "ARCHITECTURE_REQUIRED"
    assert "模型代码" in body["error"]["message"]
    assert client.get("/api/models").json()["total"] == 0
