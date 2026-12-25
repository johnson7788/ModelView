from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from backend.core.config import Settings
from backend.main import create_app
from backend.schemas.model_ir import ModelIR


def upload_demo(client: TestClient, demo_onnx_bytes: bytes, **fields):
    data = {"name": "Transformer Demo", "version": "v1"}
    data.update(fields)
    return client.post(
        "/api/models",
        data=data,
        files={
            "file": (
                "transformer_demo.onnx",
                demo_onnx_bytes,
                "application/octet-stream",
            )
        },
    )


def error_code(response) -> str:
    return response.json()["error"]["code"]


def test_health_and_empty_model_list(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "service": "modelview-studio",
        "version": "0.1.0",
    }
    models = client.get("/api/models")
    assert models.status_code == 200
    assert models.json() == {"items": [], "total": 0}


def test_upload_parse_ir_and_delete_lifecycle(client, settings, demo_onnx_bytes):
    uploaded = upload_demo(client, demo_onnx_bytes)
    assert uploaded.status_code == 201
    record = uploaded.json()
    model_id = record["id"]
    assert record["name"] == "Transformer Demo"
    assert record["version"] == "v1"
    assert record["format"] == "onnx"
    assert record["original_filename"] == "transformer_demo.onnx"
    assert record["file_size"] == len(demo_onnx_bytes)
    assert len(record["sha256"]) == 64
    assert record["parse_status"] == "uploaded"
    assert record["parse_error"] is None
    assert record["summary"] is None

    model_dir = settings.models_dir / model_id
    assert (model_dir / "model.onnx").read_bytes() == demo_onnx_bytes

    listing = client.get("/api/models").json()
    assert listing["total"] == 1
    assert listing["items"][0]["id"] == model_id
    assert client.get(f"/api/models/{model_id}").json()["id"] == model_id

    not_ready = client.get(f"/api/models/{model_id}/ir")
    assert not_ready.status_code == 409
    assert error_code(not_ready) == "IR_NOT_READY"

    parse_response = client.post(f"/api/models/{model_id}/parse")
    assert parse_response.status_code == 202
    assert parse_response.json()["parse_status"] == "parsing"

    parsed = client.get(f"/api/models/{model_id}")
    assert parsed.status_code == 200
    parsed_record = parsed.json()
    assert parsed_record["parse_status"] == "parsed"
    assert parsed_record["parse_error"] is None
    assert parsed_record["summary"]["node_count"] == 36
    assert parsed_record["summary"]["module_count"] == 6
    assert parsed_record["summary"]["total_parameters"] == 40514
    assert (model_dir / "ir.json").is_file()

    ir_response = client.get(f"/api/models/{model_id}/ir")
    assert ir_response.status_code == 200
    ir = ModelIR.model_validate(ir_response.json())
    assert ir.model_id == model_id
    assert ir.name == "Transformer Demo"
    assert ir.summary.model_dump() == parsed_record["summary"]
    assert any(node.kind == "module" for node in ir.nodes)

    # Re-parsing an already parsed model is allowed and returns to a valid state.
    reparse = client.post(f"/api/models/{model_id}/parse")
    assert reparse.status_code == 202
    assert client.get(f"/api/models/{model_id}").json()["parse_status"] == "parsed"

    deleted = client.delete(f"/api/models/{model_id}")
    assert deleted.status_code == 204
    assert not model_dir.exists()
    assert client.get(f"/api/models/{model_id}").status_code == 404
    assert client.get(f"/api/models/{model_id}/ir").status_code == 404
    assert client.get("/api/models").json()["total"] == 0


def test_upload_rejects_bad_format_empty_and_missing_files(client, demo_onnx_bytes):
    wrong_format = client.post(
        "/api/models",
        files={"file": ("weights.pt", b"abc", "application/octet-stream")},
    )
    assert wrong_format.status_code == 400
    assert error_code(wrong_format) == "UNSUPPORTED_FORMAT"

    empty = client.post(
        "/api/models",
        files={"file": ("empty.onnx", b"", "application/octet-stream")},
    )
    assert empty.status_code == 400
    assert error_code(empty) == "EMPTY_FILE"

    missing = client.post("/api/models", data={"name": "no file"})
    assert missing.status_code == 422
    assert error_code(missing) == "INVALID_REQUEST"

    assert client.get("/api/models").json()["total"] == 0


def test_invalid_onnx_reports_failure_and_can_be_retried(client, settings):
    upload = client.post(
        "/api/models",
        data={"name": "Broken", "version": "v1"},
        files={"file": ("broken.onnx", b"definitely not an onnx file", "application/octet-stream")},
    )
    assert upload.status_code == 201
    model_id = upload.json()["id"]

    first_parse = client.post(f"/api/models/{model_id}/parse")
    assert first_parse.status_code == 202
    failed = client.get(f"/api/models/{model_id}").json()
    assert failed["parse_status"] == "failed"
    assert failed["parse_error"] is not None
    assert failed["parse_error"]["code"] == "INVALID_ONNX_MODEL"
    assert "无法解析" in failed["parse_error"]["message"]

    ir = client.get(f"/api/models/{model_id}/ir")
    assert ir.status_code == 409
    assert error_code(ir) == "MODEL_PARSE_FAILED"
    assert ir.json()["error"]["message"] == failed["parse_error"]["message"]

    # A failed model keeps its file so the UI can offer a retry.
    assert (settings.models_dir / model_id / "model.onnx").is_file()
    retry = client.post(f"/api/models/{model_id}/parse")
    assert retry.status_code == 202
    assert client.get(f"/api/models/{model_id}").json()["parse_status"] == "failed"


def test_upload_limit_rejects_without_leaving_partial_model(tmp_path, demo_onnx_bytes):
    settings = Settings(
        data_dir=tmp_path / "limited",
        max_upload_bytes=100,
        log_level="WARNING",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = upload_demo(client, demo_onnx_bytes)
        assert response.status_code == 413
        assert error_code(response) == "FILE_TOO_LARGE"
        assert client.get("/api/models").json()["total"] == 0
        assert list(settings.models_dir.iterdir()) == []


def test_not_found_and_request_id_are_structured(client):
    missing = client.get("/api/models/no-such-model", headers={"X-Request-ID": "trace-123"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "MODEL_NOT_FOUND"
    assert missing.json()["request_id"] == "trace-123"
    assert missing.headers["x-request-id"] == "trace-123"

    deleted = client.delete("/api/models/no-such-model")
    assert deleted.status_code == 404
    assert error_code(deleted) == "MODEL_NOT_FOUND"

    no_body = client.post("/api/models")
    assert no_body.status_code == 422
    assert error_code(no_body) == "INVALID_REQUEST"


def test_restart_recovers_orphaned_parsing_state(tmp_path: Path, demo_onnx_bytes: bytes):
    settings = Settings(data_dir=tmp_path / "restart", parse_timeout_seconds=10, log_level="WARNING")
    first_app = create_app(settings)
    with TestClient(first_app) as first_client:
        uploaded = upload_demo(first_client, demo_onnx_bytes)
        assert uploaded.status_code == 201
        model_id = uploaded.json()["id"]
        first_app.state.repository.set_parse_state(model_id, "parsing")

    restarted = create_app(settings)
    with TestClient(restarted) as client:
        record = client.get(f"/api/models/{model_id}").json()
        assert record["parse_status"] == "failed"
        assert record["parse_error"]["code"] == "PARSE_INTERRUPTED"
        assert error_code(client.get(f"/api/models/{model_id}/ir")) == "MODEL_PARSE_FAILED"
        retry = client.post(f"/api/models/{model_id}/parse")
        assert retry.status_code == 202
        assert client.get(f"/api/models/{model_id}").json()["parse_status"] == "parsed"


def test_parse_claim_is_atomic(client, app, demo_onnx_bytes):
    uploaded = upload_demo(client, demo_onnx_bytes)
    model_id = uploaded.json()["id"]
    service = app.state.service
    with ThreadPoolExecutor(max_workers=6) as pool:
        claims = list(pool.map(lambda _: service.begin_parse(model_id), range(6)))
    assert sum(should_queue for _, should_queue in claims) == 1
    assert {record.id for record, _ in claims} == {model_id}
    assert client.get(f"/api/models/{model_id}").json()["parse_status"] == "parsing"
