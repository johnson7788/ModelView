from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn

from backend.parsers.pytorch_trace import collect_forward_trace


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "examples" / "pytorch_demo"


def load_module(folder: str):
    directory = ROOT / "examples" / folder
    path = directory / "model.py"
    name = f"modelview_trace_test_{folder}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, directory, path


def trace_demo():
    module, directory, path = load_module("pytorch_demo")
    config = json.loads((directory / "config.json").read_text())
    model = module.build_model(config)
    trace = collect_forward_trace(
        model,
        module.example_inputs(config),
        model_id="pytorch-demo",
        model_name="TinyTextModel",
        model_version="v1",
    )
    return model, trace


def hook_count(model: nn.Module) -> int:
    return sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks)  # type: ignore[attr-defined]
        for module in model.modules()
    )


def test_forward_trace_records_order_shapes_and_removes_hooks():
    model, trace = trace_demo()
    assert hook_count(model) == 0
    assert trace.status == "completed"
    assert trace.mode == "inference"
    assert trace.input_source == "example_inputs"
    assert trace.model_version == "v1"
    assert trace.event_count == len(trace.events) == 15
    assert [event.sequence for event in trace.events] == list(range(15))
    assert trace.events[0].module_path == "embedding"
    assert trace.events[0].inputs[0].shape == [2, 8]
    assert trace.events[0].inputs[0].dtype == "int64"
    assert trace.events[0].outputs[0].shape == [2, 8, 16]
    assert trace.events[3].module_path == "encoder.attention"
    assert trace.events[3].is_leaf is False
    assert trace.events[4].parent_event_id == trace.events[3].event_id
    assert trace.events[0].outputs[0].requires_grad is False
    assert trace.events[0].outputs[0].stats is not None
    assert trace.events[0].outputs[0].stats.mean is not None
    assert trace.parameter_summary is not None
    assert trace.parameter_summary.total == 3312
    assert trace.parameter_summary.trainable == 3312
    assert all(event.duration_ms is not None and event.duration_ms >= 0 for event in trace.events)
    assert trace.inputs[0].name == "token_ids"
    assert trace.outputs[0].shape == [2, 8, 32]
    assert trace.events[0].inputs[0].tensor_ref == "e0000:in:0"
    assert trace.events[0].outputs[0].tensor_ref == "e0000:out:0"
    assert hook_count(model) == 0


def test_multimodal_trace_distinguishes_repeated_module_calls():
    module, directory, _path = load_module("multimodal_demo")
    config = json.loads((directory / "config.json").read_text())
    model = module.build_model(config)
    trace = collect_forward_trace(
        model,
        module.example_inputs(config),
        model_id="multimodal-demo",
        model_name="TinyMultimodal",
        model_version="v1",
    )
    assert trace.status == "completed"
    names = [tensor.name for tensor in trace.inputs]
    assert names == ["pixel_values", "token_ids"]
    repeated = [
        event for event in trace.events if event.module_path == "fusion.image_norm"
    ]
    assert [event.call_index for event in repeated] == [1, 2]
    assert repeated[0].event_id != repeated[1].event_id
    assert repeated[0].call_key == "py:mod:fusion.image_norm#1"
    assert repeated[1].call_key == "py:mod:fusion.image_norm#2"
    assert hook_count(model) == 0


class FailingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x):
        self.linear(x)
        raise RuntimeError("trace failure probe")


def test_forward_trace_failure_still_removes_hooks():
    model = FailingModel()
    trace = collect_forward_trace(
        model,
        (torch.randn(1, 3),),
        model_id="failing",
        model_name="failing",
        model_version="v1",
    )
    assert trace.status == "failed"
    assert trace.error and "trace failure probe" in trace.error
    assert hook_count(model) == 0


def upload_pytorch_demo(client):
    files = {
        "code": ("model.py", (DEMO_DIR / "model.py").read_bytes(), "text/x-python"),
        "config": (
            "config.json",
            (DEMO_DIR / "config.json").read_bytes(),
            "application/json",
        ),
        "weights": (
            "weights.safetensors",
            (DEMO_DIR / "weights.safetensors").read_bytes(),
            "application/octet-stream",
        ),
    }
    response = client.post(
        "/api/models/pytorch",
        data={"name": "Trace Demo", "version": "v1"},
        files=files,
    )
    assert response.status_code == 201
    model_id = response.json()["id"]
    assert client.post(f"/api/models/{model_id}/parse").status_code == 202
    assert client.get(f"/api/models/{model_id}").json()["parse_status"] == "parsed"
    return model_id


def test_trace_api_persists_and_replays_without_reinference(client, settings):
    model_id = upload_pytorch_demo(client)
    response = client.post(f"/api/models/{model_id}/trace", json={"mode": "inference"})
    assert response.status_code == 201, response.text
    trace = response.json()
    assert trace["status"] == "completed"
    assert trace["model_id"] == model_id
    assert trace["model_version"] == "v1"
    assert trace["mode"] == "inference"
    assert trace["input_source"] == "example_inputs"
    assert trace["event_count"] == 15
    assert trace["parameter_summary"]["total"] == 3312
    assert trace["parameter_summary"]["trainable"] == 3312
    assert trace["flops_estimate"]["estimated_flops"] == 87808
    assert trace["events"][0]["outputs"][0]["stats"]["mean"] is not None
    assert trace["events"][0]["node_id"] == "py:mod:embedding"
    assert trace["events"][0]["inputs"][0]["tensor_ref"] == "e0000:in:0"
    assert trace["events"][0]["outputs"][0]["tensor_ref"] == "e0000:out:0"
    nodes = {node["id"] for node in client.get(f"/api/models/{model_id}/ir").json()["nodes"]}
    assert all(event["node_id"] in nodes for event in trace["events"])
    assert client.get(f"/api/models/{model_id}/ir").json()["execution"] is None

    saved_path = settings.models_dir / model_id / "traces" / f"{trace['id']}.json"
    assert saved_path.is_file()
    listing = client.get(f"/api/models/{model_id}/traces").json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == trace["id"]
    replayed = client.get(f"/api/models/{model_id}/traces/{trace['id']}").json()
    assert [event["sequence"] for event in replayed["events"]] == list(range(15))
    assert [event["event_id"] for event in replayed["events"]] == [
        event["event_id"] for event in trace["events"]
    ]

    second = client.post(f"/api/models/{model_id}/trace").json()
    assert second["id"] != trace["id"]
    assert client.get(f"/api/models/{model_id}/traces").json()["total"] == 2
    assert client.get(f"/api/models/{model_id}/traces/not-a-trace").status_code == 404


def test_trace_api_rejects_onnx_with_clear_code(client, demo_onnx_bytes):
    uploaded = client.post(
        "/api/models",
        data={"name": "ONNX Trace", "version": "v1"},
        files={"file": ("demo.onnx", demo_onnx_bytes, "application/octet-stream")},
    ).json()
    assert client.post(f"/api/models/{uploaded['id']}/parse").status_code == 202
    response = client.post(f"/api/models/{uploaded['id']}/trace")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "TRACE_UNSUPPORTED_FORMAT"
