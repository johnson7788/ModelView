from __future__ import annotations

import pytest

from backend.example_catalog import EXAMPLE_SPECS


def test_examples_catalog_lists_seven_builtins_before_any_import(client):
    response = client.get("/api/examples")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 7
    assert [item["slug"] for item in body["items"]] == [
        "transformer-demo",
        "tinytext-v1",
        "attention-demo",
        "moe-demo",
        "multimodal-demo",
        "tinytext-v2",
        "jepa-demo",
    ]
    assert all(item["imported_model_id"] is None for item in body["items"])
    transformer = body["items"][0]
    assert transformer["format"] == "onnx"
    assert transformer["summary"] == {
        "node_count": 36,
        "module_count": 6,
        "edge_count": 45,
        "parameter_count": 28,
        "total_parameters": 40514,
        "input_count": 1,
        "output_count": 1,
    }
    assert all(item["trace_supported"] == (item["format"] == "pytorch") for item in body["items"])


def test_importing_example_is_idempotent_and_parse_matches_catalog(client, settings):
    first = client.post("/api/examples/transformer-demo/import")
    assert first.status_code == 200
    record = first.json()
    assert record["id"] == "example-transformer-demo"
    assert record["parse_status"] == "uploaded"
    assert record["name"] == "Transformer Demo"
    assert [artifact["role"] for artifact in record["artifacts"]] == ["model"]
    assert (settings.models_dir / record["id"] / "model.onnx").is_file()

    second = client.post("/api/examples/transformer-demo/import")
    assert second.status_code == 200
    assert second.json()["id"] == record["id"]
    assert client.get("/api/models").json()["total"] == 1
    listed = client.get("/api/examples").json()["items"][0]
    assert listed["imported_model_id"] == record["id"]
    assert listed["imported_parse_status"] == "uploaded"

    parsed = client.post(f"/api/models/{record['id']}/parse")
    assert parsed.status_code == 202
    after = client.get(f"/api/models/{record['id']}").json()
    assert after["parse_status"] == "parsed"
    assert after["summary"]["node_count"] == 36
    assert after["summary"]["total_parameters"] == 40514
    listed = client.get("/api/examples").json()["items"][0]
    assert listed["imported_parse_status"] == "parsed"

    client.delete(f"/api/models/{record['id']}")
    listed = client.get("/api/examples").json()["items"][0]
    assert listed["imported_model_id"] is None
    reimported = client.post("/api/examples/transformer-demo/import")
    assert reimported.status_code == 200
    assert reimported.json()["id"] == record["id"]


@pytest.mark.parametrize("spec", EXAMPLE_SPECS, ids=lambda spec: spec.slug)
def test_every_builtin_example_can_be_imported_and_parsed(client, spec):
    imported = client.post(f"/api/examples/{spec.slug}/import")
    assert imported.status_code == 200
    record = imported.json()
    assert record["id"] == spec.model_id
    assert record["format"] == spec.format
    assert {artifact["role"] for artifact in record["artifacts"]} >= (
        {"model"} if spec.format == "onnx" else {"code", "config", "weights"}
    )

    assert client.post(f"/api/models/{record['id']}/parse").status_code == 202
    parsed = client.get(f"/api/models/{record['id']}").json()
    assert parsed["parse_status"] == "parsed", parsed["parse_error"]
    assert parsed["summary"] == spec.summary.model_dump()
    assert client.get(f"/api/models/{record['id']}/ir").status_code == 200
    assert client.get("/api/models").json()["total"] == 1


def test_unknown_example_slug_returns_stable_404(client):
    missing = client.post("/api/examples/not-a-real-example/import")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "EXAMPLE_NOT_FOUND"
    assert client.get("/api/models").json()["total"] == 0


def test_jepa_world_model_exposes_context_ema_target_and_action_predictor(client):
    imported = client.post("/api/examples/jepa-demo/import")
    assert imported.status_code == 200
    assert client.post("/api/models/example-jepa-demo/parse").status_code == 202
    parsed = client.get("/api/models/example-jepa-demo").json()
    assert parsed["parse_status"] == "parsed", parsed["parse_error"]
    assert parsed["summary"] == {
        "node_count": 22,
        "module_count": 4,
        "edge_count": 26,
        "parameter_count": 25,
        "total_parameters": 3776,
        "input_count": 3,
        "output_count": 2,
    }
    ir = client.get("/api/models/example-jepa-demo/ir").json()
    nodes = {node["id"]: node for node in ir["nodes"]}
    paths = {node["name"]: node for node in ir["nodes"] if node["kind"] == "module"}
    assert paths["context_encoder"]["op_type"] == "JEPAEncoder"
    assert paths["target_encoder"]["op_type"] == "JEPAEncoder"
    assert paths["predictor"]["op_type"] == "JEPAPredictorBlock"
    assert paths["predictor"]["category"] == "block"
    assert nodes["py:mod:target_encoder"]["parameters"]["trainable"] == 0
    assert nodes["py:mod:context_encoder"]["parameters"]["trainable"] == 1152
    assert nodes["py:mod:predictor"]["parameters"]["total"] == 1472
    assert {tensor["shape"][-1] for tensor in ir["inputs"] if tensor["name"].endswith("_pixels")} == {8}
    assert all(tensor["shape"] == [2, 4, 16] for tensor in ir["outputs"])

    trace = client.post(
        "/api/models/example-jepa-demo/trace",
        json={"mode": "inference"},
    )
    assert trace.status_code == 201, trace.text
    events = trace.json()["events"]
    module_paths = [event["module_path"] for event in events]
    assert module_paths.index("context_encoder") < module_paths.index("predictor")
    assert module_paths.index("predictor") < module_paths.index("target_encoder")
    assert {"context_encoder", "predictor", "target_encoder"} <= set(module_paths)
