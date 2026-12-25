from __future__ import annotations

import json

import pytest

from backend.hub_architecture import (
    HubArchitectureError,
    HubSnapshot,
    build_architecture_ir,
    fetch_hub_snapshot,
    parse_hub_reference,
)
from backend.schemas.validation import validate_model_ir


DEEPSEEK_URL = (
    "https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214"
)


def _deepseek_config() -> dict:
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "n_routed_experts": 384,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "num_nextn_predict_layers": 3,
            "sliding_window": 128,
            "engram_layer_ids": [1, 14],
            "dspark_block_size": 5,
        },
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "downsample_ratio": 3,
        },
    }


def _snapshot() -> HubSnapshot:
    config = _deepseek_config()
    config_bytes = json.dumps(config).encode("utf-8")
    index = {
        "metadata": {"total_size": 510286023000},
        "weight_map": {
            "embed.weight": "model-00001-of-00002.safetensors",
            "layer.weight": "model-00002-of-00002.safetensors",
        },
    }
    index_bytes = json.dumps(index).encode("utf-8")
    return HubSnapshot(
        provider="modelscope",
        repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        revision="main",
        source_url=DEEPSEEK_URL,
        resolved_endpoint="https://www.modelscope.cn",
        config_url=f"{DEEPSEEK_URL}/resolve/main/config.json",
        config=config,
        config_bytes=config_bytes,
        index_filename="model.safetensors.index.json",
        index_bytes=index_bytes,
        index=index,
        weight_file_count=48,
        weight_bytes=510296712944,
        file_count=86,
        code_candidates=["inference/model.py"],
    )


def test_hub_reference_supports_model_scope_urls_hf_urls_and_bare_ids():
    reference = parse_hub_reference(DEEPSEEK_URL)
    assert reference.provider == "modelscope"
    assert reference.repo_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert reference.source_url == DEEPSEEK_URL

    hugging = parse_hub_reference("https://huggingface.co/meta-llama/Llama-3.1-8B")
    assert hugging.provider == "huggingface"
    mirror = parse_hub_reference("https://hf-mirror.com/Qwen/Qwen3-8B")
    assert mirror.provider == "huggingface"
    assert parse_hub_reference("deepseek-ai/DeepSeek-V3", "modelscope").provider == "modelscope"

    with pytest.raises(HubArchitectureError) as excinfo:
        parse_hub_reference("https://example.com/model/evil")
    assert excinfo.value.code == "UNSUPPORTED_HUB_HOST"
    with pytest.raises(HubArchitectureError) as excinfo:
        parse_hub_reference("https://www.modelscope.cn/models/deepseek-ai/X", "huggingface")
    assert excinfo.value.code == "HUB_PROVIDER_MISMATCH"


def test_deepseek_v41_config_derives_layers_experts_and_parameter_estimate():
    snapshot = _snapshot()
    ir, info = build_architecture_ir(snapshot, "arch-test", "DeepSeek-V4.1-Flash-1214", "config")
    validate_model_ir(ir)
    assert ir.format == "architecture"
    assert ir.framework == "modelscope"
    assert ir.summary.model_dump() == {
        "node_count": 14,
        "module_count": 4,
        "edge_count": 21,
        "parameter_count": 7,
        "total_parameters": 555579495424,
        "input_count": 2,
        "output_count": 1,
    }
    assert info["source_kind"] == "config_derived"
    assert info["family"] == "DeepSeek"
    assert info["layer_count"] == 40
    assert info["hidden_size"] == 5120
    assert info["expert_count"] == 384
    assert info["active_experts"] == 6
    assert info["shared_experts"] == 1
    assert info["weights"] == {
        "file_count": 48,
        "bytes": 510296712944,
        "downloaded": False,
    }
    assert info["index"]["shard_count"] == 2
    assert info["index"]["tensor_count"] == 2
    assert info["parameter_estimate"]["total"] == ir.summary.total_parameters
    assert info["parameter_estimate"]["active"] < ir.summary.total_parameters
    assert "MoE · 384 experts · top-6" in info["features"]
    assert "vision tower · 32 layers" in info["features"]
    assert "DSpark draft head" in info["features"]
    assert {node.name for node in ir.nodes if node.parent_id is None} == {
        "input_ids",
        "pixel_values",
        "Token embedding",
        "Vision encoder",
        "Decoder stack ×40",
        "Final norm",
        "LM head",
        "logits",
    }
    decoder = next(node for node in ir.nodes if node.name == "Decoder stack ×40")
    assert decoder.op_type == "DecoderStack"
    assert decoder.attributes["repeatable"] is True
    assert decoder.parameters is not None
    assert all(edge.source != edge.target for edge in ir.edges)


def test_dense_llama_config_falls_back_to_gqa_without_moe():
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 50,
        "torch_dtype": "float32",
    }
    bytes_ = json.dumps(config).encode("utf-8")
    snapshot = HubSnapshot(
        provider="huggingface",
        repo_id="org/tiny-llama",
        revision="main",
        source_url="https://huggingface.co/org/tiny-llama",
        resolved_endpoint="https://hf-mirror.com",
        config_url="https://hf-mirror.com/org/tiny-llama/resolve/main/config.json",
        config=config,
        config_bytes=bytes_,
    )
    ir, info = build_architecture_ir(snapshot, "arch-llama", "tiny-llama", "config")
    validate_model_ir(ir)
    assert info["family"] == "LLaMA"
    assert info["attention_type"] == "Grouped-Query Attention"
    assert info["expert_count"] is None
    assert info["parameter_estimate"]["total"] == ir.summary.total_parameters
    assert "Decoder stack ×2" in {node.name for node in ir.nodes}
    assert all("moe" not in node.id for node in ir.nodes)
    assert any("Grouped-Query Attention" in text for text in info["features"])


def test_modelscope_fetch_reads_only_config_and_index(monkeypatch):
    from backend import hub_architecture as module

    calls: list[str] = []
    files = {
        "Code": 200,
        "Data": {
            "Files": [
                {"Path": "config.json", "Type": "blob", "Size": 221},
                {"Path": "model.safetensors.index.json", "Type": "blob", "Size": 170},
                {"Path": "model-00001-of-00002.safetensors", "Type": "blob", "Size": 8000},
                {"Path": "model-00002-of-00002.safetensors", "Type": "blob", "Size": 9000},
            ]
        },
    }
    index = {"metadata": {"total_size": 17000}, "weight_map": {"w": "model-00001-of-00002.safetensors"}}

    def fake_http(url: str, timeout: float, limit: int):
        calls.append(url)
        if "/repo/files" in url:
            return json.dumps(files).encode("utf-8"), url
        if url.endswith("/config.json"):
            return json.dumps(_deepseek_config()).encode("utf-8"), url
        if url.endswith("model.safetensors.index.json"):
            return json.dumps(index).encode("utf-8"), url
        raise AssertionError(f"unexpected download URL: {url}")

    monkeypatch.setattr(module, "_http_get", fake_http)
    snapshot = fetch_hub_snapshot(DEEPSEEK_URL, timeout=1, max_metadata_bytes=10000)
    assert snapshot.provider == "modelscope"
    assert snapshot.weight_file_count == 2
    assert snapshot.weight_bytes == 17000
    assert snapshot.index_filename == "model.safetensors.index.json"
    assert snapshot.index is not None
    assert all(path.endswith(("config.json", "files?Recursive=true", ".index.json")) for path in calls)
    assert not any(path.endswith((".safetensors", ".bin", ".pt")) for path in calls)


def test_architecture_import_route_persists_derived_graph_without_weights(client, monkeypatch):
    import backend.service as service_module

    monkeypatch.setattr(service_module, "fetch_hub_snapshot", lambda *args, **kwargs: _snapshot())
    response = client.post(
        "/api/architecture/import",
        json={"reference": DEEPSEEK_URL, "provider": "auto"},
    )
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["format"] == "architecture"
    assert record["parse_status"] == "parsed"
    assert record["summary"]["total_parameters"] == 555579495424
    assert record["original_filename"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert [artifact["role"] for artifact in record["artifacts"]] == ["config", "index"]
    assert all(not artifact["filename"].endswith(".safetensors") for artifact in record["artifacts"])
    assert record["file_size"] < 100_000
    assert record["file_size"] == sum(artifact["size"] for artifact in record["artifacts"])

    ir = client.get(f"/api/models/{record['id']}/ir").json()
    assert ir["metadata"]["architecture_source"] == "config_derived"
    assert ir["metadata"]["weights_loaded"] is False
    assert ir["metadata"]["architecture_import"]["layer_count"] == 40
    assert ir["metadata"]["architecture_import"]["weights"]["downloaded"] is False

    again = client.post("/api/architecture/import", json={"reference": DEEPSEEK_URL})
    assert again.status_code == 200
    assert again.json()["id"] == record["id"]
    assert client.get("/api/models").json()["total"] == 1

    trace = client.post(f"/api/models/{record['id']}/trace", json={"mode": "inference"})
    assert trace.status_code == 422
    assert "配置推导图" in trace.json()["error"]["message"]
    assert client.get(f"/api/models/{record['id']}/source").status_code == 404
