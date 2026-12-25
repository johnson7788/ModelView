"""Read a lightweight architecture description from a model hub.

Only configuration metadata is downloaded: ``config.json`` and, when it is
small enough, the safetensors index JSON. No weight shard or Python model code
is downloaded or executed. The resulting ModelIR is explicitly marked as
config-derived rather than parsed from a checkpoint.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from http.client import HTTPException
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from backend.schemas.model_ir import (
    ModelEdge,
    ModelIR,
    ModelNode,
    ModelSummary,
    NodeParameters,
    ParameterInfo,
    TensorSpec,
)


Provider = Literal["huggingface", "modelscope"]
_REPO_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_MODEL_SCOPE_HOSTS = {"www.modelscope.cn", "modelscope.cn"}
_HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf-mirror.com", "www.hf-mirror.com"}
_DEFAULT_HF_ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")
_DEFAULT_MODELSCOPE_ENDPOINT = "https://www.modelscope.cn"
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


class HubArchitectureError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class HubReference:
    provider: Provider
    repo_id: str
    revision: str = "main"

    @property
    def source_url(self) -> str:
        if self.provider == "modelscope":
            return f"https://www.modelscope.cn/models/{self.repo_id}"
        return f"https://huggingface.co/{self.repo_id}"


@dataclass(frozen=True)
class HubFile:
    path: str
    size: int


@dataclass
class HubSnapshot:
    provider: Provider
    repo_id: str
    revision: str
    source_url: str
    resolved_endpoint: str
    config_url: str
    config: dict[str, Any]
    config_bytes: bytes
    index_filename: str | None = None
    index_bytes: bytes | None = None
    index: dict[str, Any] | None = None
    weight_file_count: int | None = None
    weight_bytes: int | None = None
    file_count: int | None = None
    code_candidates: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def parse_hub_reference(value: str, provider: str = "auto") -> HubReference:
    reference = (value or "").strip()
    if not reference:
        raise HubArchitectureError(
            "INVALID_HUB_REFERENCE",
            "请输入 Hugging Face / ModelScope 的模型页链接，或“组织/模型名”格式的 repo id。",
        )
    if provider not in {"auto", "huggingface", "modelscope"}:
        raise HubArchitectureError("INVALID_HUB_PROVIDER", "仓库来源只支持自动识别、Hugging Face 或 ModelScope。")

    detected: Provider | None = None
    if "://" in reference:
        parsed = urlparse(reference)
        host = (parsed.hostname or "").lower()
        path_parts = [part for part in parsed.path.split("/") if part]
        if host in _MODEL_SCOPE_HOSTS:
            detected = "modelscope"
            if path_parts and path_parts[0] == "models":
                path_parts = path_parts[1:]
        elif host in _HF_HOSTS:
            detected = "huggingface"
            if path_parts and path_parts[0] == "models":
                path_parts = path_parts[1:]
        else:
            raise HubArchitectureError(
                "UNSUPPORTED_HUB_HOST",
                "仅支持 huggingface.co / hf-mirror.com 或 modelscope.cn 的模型仓库链接。",
            )
        parts = path_parts[:2]
    else:
        parts = reference.strip("/").split("/")
        if len(parts) != 2:
            raise HubArchitectureError(
                "INVALID_HUB_REFERENCE",
                "repo id 应该形如 owner/model-name；也可以直接粘贴完整模型页链接。",
            )
        detected = None

    if len(parts) != 2 or not all(_REPO_PART.fullmatch(part) for part in parts):
        raise HubArchitectureError(
            "INVALID_HUB_REFERENCE",
            "无法从这个地址识别 owner/model-name。请确认使用的是模型仓库页面，而不是文件或讨论页。",
        )
    if provider != "auto" and detected is not None and provider != detected:
        raise HubArchitectureError(
            "HUB_PROVIDER_MISMATCH",
            "链接所属站点和所选的仓库来源不一致，请选择“自动识别”或切换来源。",
        )
    selected: Provider = detected or ("modelscope" if provider == "modelscope" else "huggingface")
    return HubReference(provider=selected, repo_id="/".join(parts))


def _http_get(url: str, timeout: float, limit: int) -> tuple[bytes, str]:
    request = Request(
        url,
        headers={
            "User-Agent": "ModelView-Studio/0.2 architecture-metadata-reader",
            "Accept": "application/json,text/plain,*/*",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise HubArchitectureError(
                    "HUB_METADATA_TOO_LARGE",
                    "远程元数据超过读取上限；为避免下载权重，本次请求已取消。",
                )
            body = response.read(limit + 1)
            if len(body) > limit:
                raise HubArchitectureError(
                    "HUB_METADATA_TOO_LARGE",
                    "远程元数据超过读取上限；为避免下载权重，本次请求已取消。",
                )
            return body, response.geturl()
    except HTTPError as exc:
        if exc.code == 404:
            raise HubArchitectureError("HUB_FILE_NOT_FOUND", "远程仓库里没有找到需要的配置文件。") from exc
        if exc.code in (401, 403):
            raise HubArchitectureError(
                "HUB_ACCESS_DENIED",
                f"无法读取该远程仓库（HTTP {exc.code}）。它可能需要登录，或当前网络无权访问。",
            ) from exc
        raise HubArchitectureError(
            "HUB_FETCH_FAILED", f"远程仓库返回 HTTP {exc.code}，暂时无法读取元数据。"
        ) from exc
    except HTTPException as exc:
        raise HubArchitectureError(
            "HUB_FETCH_FAILED", f"远程仓库返回了无法解析的 HTTP 响应：{str(exc)[:180]}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise HubArchitectureError(
            "HUB_UNREACHABLE", f"无法连接远程模型仓库：{str(exc)[:180]}"
        ) from exc


def _json_object(body: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HubArchitectureError("HUB_CONFIG_INVALID", f"{label} 不是合法的 JSON。") from exc
    if not isinstance(value, dict):
        raise HubArchitectureError("HUB_CONFIG_INVALID", f"{label} 顶层必须是 JSON 对象。")
    return value


def _pick_file(files: list[HubFile], predicate, *, shallow: bool = True) -> HubFile | None:
    matches = [item for item in files if predicate(item.path)]
    if not matches:
        return None
    return min(
        matches,
        key=lambda item: (item.path.count("/") if shallow else 0, len(item.path), item.path),
    )


def _files_from_hf(items: list[Any]) -> list[HubFile]:
    files: list[HubFile] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "file":
            continue
        path = item.get("path")
        size = item.get("size")
        if isinstance(path, str):
            files.append(HubFile(path=path, size=int(size) if isinstance(size, (int, float)) else 0))
    return files


def _files_from_modelscope(payload: dict[str, Any]) -> list[HubFile]:
    data = payload.get("Data") if isinstance(payload.get("Data"), dict) else {}
    raw = data.get("Files") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        return []
    files: list[HubFile] = []
    for item in raw:
        if not isinstance(item, dict) or item.get("Type") != "blob":
            continue
        path = item.get("Path")
        size = item.get("Size")
        if isinstance(path, str):
            files.append(HubFile(path=path, size=int(size) if isinstance(size, (int, float)) else 0))
    return files


def _attach_index(snapshot: HubSnapshot, files: list[HubFile], timeout: float, limit: int) -> None:
    index_meta = _pick_file(files, lambda path: path.endswith(".safetensors.index.json"))
    if index_meta is None:
        return
    if index_meta.size and index_meta.size > limit:
        snapshot.notes.append(
            f"权重索引 {index_meta.path} 有 {index_meta.size} 字节，超过读取上限，已跳过。"
        )
        return
    try:
        index_body, _ = _http_get(
            _raw_url(snapshot, index_meta.path),
            timeout,
            limit,
        )
    except HubArchitectureError as exc:
        snapshot.notes.append(f"可选权重索引读取失败（{exc.code}），不影响配置推导图。")
        return
    snapshot.index_filename = index_meta.path
    snapshot.index_bytes = index_body
    try:
        parsed = json.loads(index_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        snapshot.notes.append("可选权重索引不是合法 JSON，已忽略索引统计。")
        return
    if isinstance(parsed, dict):
        snapshot.index = parsed


def _raw_url(snapshot: HubSnapshot, path: str) -> str:
    repo = quote(snapshot.repo_id, safe="/")
    file_path = quote(path, safe="/")
    if snapshot.provider == "modelscope":
        return f"{snapshot.resolved_endpoint}/models/{repo}/resolve/{snapshot.revision}/{file_path}"
    return f"{snapshot.resolved_endpoint}/{repo}/resolve/{snapshot.revision}/{file_path}"


def _summarize_files(snapshot: HubSnapshot, files: list[HubFile]) -> None:
    snapshot.file_count = len(files)
    weights = [
        item
        for item in files
        if item.path.lower().endswith(_WEIGHT_SUFFIXES) and not item.path.endswith(".index.json")
    ]
    snapshot.weight_file_count = len(weights) or None
    snapshot.weight_bytes = sum(item.size for item in weights) if weights else None
    snapshot.code_candidates = [
        item.path
        for item in files
        if item.path.endswith(".py") and item.path.count("/") <= 1
    ][:24]


def _load_huggingface(
    reference: HubReference,
    *,
    timeout: float,
    limit: int,
    endpoints: tuple[str, ...],
) -> HubSnapshot:
    repo = quote(reference.repo_id, safe="/")
    failures: list[str] = []
    for raw_endpoint in endpoints:
        endpoint = raw_endpoint.rstrip("/")
        if not endpoint:
            continue
        try:
            body, _ = _http_get(
                f"{endpoint}/api/models/{repo}/tree/main?recursive=true",
                timeout,
                limit,
            )
            items = json.loads(body.decode("utf-8"))
            if not isinstance(items, list):
                raise HubArchitectureError("HUB_LIST_INVALID", "Hugging Face 返回的文件列表格式异常。")
            files = _files_from_hf(items)
        except (UnicodeDecodeError, json.JSONDecodeError):
            failures.append(f"{endpoint}: 返回的文件列表不是 JSON")
            continue
        except HubArchitectureError as exc:
            failures.append(f"{endpoint}: {exc.code}")
            continue

        config_file = _pick_file(files, lambda path: path == "config.json")
        if config_file is None:
            failures.append(f"{endpoint}: 没有 config.json")
            continue
        config_url = f"{endpoint}/{repo}/resolve/{reference.revision}/config.json"
        try:
            config_body, final_url = _http_get(config_url, timeout, limit)
        except HubArchitectureError as exc:
            failures.append(f"{endpoint}: {exc.code}")
            continue
        config = _json_object(config_body, "config.json")
        snapshot = HubSnapshot(
            provider=reference.provider,
            repo_id=reference.repo_id,
            revision=reference.revision,
            source_url=reference.source_url,
            resolved_endpoint=endpoint,
            config_url=final_url if final_url.startswith("http") else config_url,
            config=config,
            config_bytes=config_body,
        )
        _summarize_files(snapshot, files)
        _attach_index(snapshot, files, timeout, limit)
        return snapshot
    detail = "；".join(failures[-3:]) if failures else "没有可用端点"
    raise HubArchitectureError(
        "HUB_REPOSITORY_UNAVAILABLE",
        f"未能读取这个 Hugging Face 仓库：{detail}。请确认 repo id/链接存在且包含 config.json。",
    )


def _load_modelscope(
    reference: HubReference,
    *,
    timeout: float,
    limit: int,
    endpoint: str,
) -> HubSnapshot:
    base = endpoint.rstrip("/")
    repo = quote(reference.repo_id, safe="/")
    try:
        body, _ = _http_get(
            f"{base}/api/v1/models/{repo}/repo/files?Recursive=true",
            timeout,
            limit,
        )
    except HubArchitectureError as exc:
        raise HubArchitectureError(
            "HUB_REPOSITORY_UNAVAILABLE",
            f"未能读取这个 ModelScope 仓库：{exc.message}",
        ) from exc
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HubArchitectureError("HUB_LIST_INVALID", "ModelScope 返回的文件列表不是 JSON。") from exc
    if not isinstance(payload, dict) or payload.get("Code") not in (200, "200", 0):
        message = payload.get("Message") if isinstance(payload, dict) else "未知错误"
        raise HubArchitectureError(
            "HUB_REPOSITORY_UNAVAILABLE", f"ModelScope 仓库不可用：{message or '未知错误'}"
        )
    files = _files_from_modelscope(payload)
    config_file = _pick_file(files, lambda path: path == "config.json")
    if config_file is None:
        raise HubArchitectureError(
            "HUB_CONFIG_NOT_FOUND",
            "ModelScope 仓库根目录没有 config.json，暂时无法基于配置生成架构。",
        )
    # ModelScope commonly accepts both main and master; main is the canonical branch here.
    snapshot = HubSnapshot(
        provider=reference.provider,
        repo_id=reference.repo_id,
        revision=reference.revision,
        source_url=reference.source_url,
        resolved_endpoint=base,
        config_url="",
        config={},
        config_bytes=b"",
    )
    config_url = _raw_url(snapshot, config_file.path)
    try:
        config_body, final_url = _http_get(config_url, timeout, limit)
    except HubArchitectureError as exc:
        raise HubArchitectureError(
            "HUB_CONFIG_NOT_FOUND", f"无法下载 ModelScope 的 config.json：{exc.message}"
        ) from exc
    snapshot.config_url = final_url if final_url.startswith("http") else config_url
    snapshot.config_bytes = config_body
    snapshot.config = _json_object(config_body, "config.json")
    _summarize_files(snapshot, files)
    _attach_index(snapshot, files, timeout, limit)
    return snapshot


def fetch_hub_snapshot(
    reference: str | HubReference,
    *,
    provider: str = "auto",
    timeout: float = 20.0,
    max_metadata_bytes: int = 32 * 1024 * 1024,
    hf_endpoints: tuple[str, ...] = _DEFAULT_HF_ENDPOINTS,
    modelscope_endpoint: str = _DEFAULT_MODELSCOPE_ENDPOINT,
) -> HubSnapshot:
    ref = reference if isinstance(reference, HubReference) else parse_hub_reference(reference, provider)
    if ref.provider == "modelscope":
        return _load_modelscope(
            ref,
            timeout=timeout,
            limit=max_metadata_bytes,
            endpoint=modelscope_endpoint,
        )
    return _load_huggingface(
        ref,
        timeout=timeout,
        limit=max_metadata_bytes,
        endpoints=hf_endpoints,
    )


# ---------------------------------------------------------------------------
# Config → logical architecture graph


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_int(source: dict[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        value = source.get(key)
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            return int(value)
    return default


def _first_bool(source: dict[str, Any], *keys: str, default: bool = False) -> bool:
    for key in keys:
        value = source.get(key)
        if isinstance(value, bool):
            return value
    return default


def _find_named_dict(
    config: dict[str, Any], names: tuple[str, ...], depth: int = 0
) -> dict[str, Any] | None:
    for name in names:
        value = config.get(name)
        if isinstance(value, dict) and value:
            return value
    if depth > 0:
        for value in config.values():
            if isinstance(value, dict) and value:
                found = _find_named_dict(value, names, depth - 1)
                if found is not None:
                    return found
    return None


def _text_config(config: dict[str, Any]) -> dict[str, Any]:
    found = _find_named_dict(
        config, ("text_config", "language_config", "llm_config", "transformer_config"), depth=2
    )
    if found is not None:
        return found
    return config


def _vision_config(config: dict[str, Any]) -> dict[str, Any] | None:
    return _find_named_dict(config, ("vision_config", "vision_tower_config"), depth=2)


def _family(model_type: str, architectures: list[str], expert_count: int) -> str:
    haystack = f"{model_type} {' '.join(architectures)}".lower()
    if "deepseek" in haystack:
        return "DeepSeek"
    if "qwen" in haystack:
        return "Qwen"
    if "llama" in haystack:
        return "LLaMA"
    if "mixtral" in haystack:
        return "Mixtral"
    if expert_count > 0:
        return "MoE Transformer"
    return "Transformer"


def _architecture_fields(config: dict[str, Any]) -> dict[str, Any]:
    text = _text_config(config)
    vision = _vision_config(config)
    raw_architectures = config.get("architectures") or text.get("architectures") or []
    if isinstance(raw_architectures, str):
        raw_architectures = [raw_architectures]
    architectures = (
        [str(item) for item in raw_architectures if isinstance(item, str)]
        if isinstance(raw_architectures, list)
        else []
    )
    hidden = _first_int(text, "hidden_size", "d_model", "n_embd", "dim", default=0)
    layers = _first_int(text, "num_hidden_layers", "n_layer", "num_layers", "n_layers", default=0)
    heads = _first_int(text, "num_attention_heads", "n_head", "n_heads", default=0)
    kv_heads = _first_int(
        text,
        "num_key_value_heads",
        "num_key_value_heads",
        default=heads,
    )
    head_dim = _first_int(text, "head_dim", default=hidden // heads if heads else 0)
    if head_dim <= 0 and heads > 0 and hidden > 0:
        head_dim = hidden // heads
    vocab = _first_int(text, "vocab_size", "vocab", default=0)
    ffn = _first_int(text, "intermediate_size", "ffn_dim", "feed_forward_proj_dim", default=0)
    moe_ffn = _first_int(
        text,
        "moe_intermediate_size",
        "expert_intermediate_size",
        "moe_inter_dim",
        default=ffn,
    )
    experts = _first_int(
        text,
        "n_routed_experts",
        "num_experts",
        "num_local_experts",
        "n_experts",
        default=0,
    )
    active_experts = _first_int(
        text,
        "num_experts_per_tok",
        "num_experts_per_token",
        "num_activated_experts",
        "top_k",
        default=experts if experts else 0,
    )
    shared = _first_int(text, "n_shared_experts", "num_shared_experts", default=0)
    if hidden <= 0 or layers <= 0:
        raise HubArchitectureError(
            "UNSUPPORTED_CONFIG",
            "从 config.json 里没有找到 hidden_size / num_hidden_layers 等 Transformer 结构字段，"
            "当前推导器只支持 decoder-only / multimodal Transformer 配置。",
        )
    if heads <= 0:
        raise HubArchitectureError(
            "UNSUPPORTED_CONFIG",
            "从 config.json 里没有找到有效的 num_attention_heads，无法推导注意力结构。",
        )
    if kv_heads <= 0:
        kv_heads = heads
    if head_dim <= 0:
        head_dim = hidden // heads
    if head_dim <= 0:
        raise HubArchitectureError(
            "UNSUPPORTED_CONFIG", "config.json 中的 hidden_size / num_attention_heads 无法导出有效 head_dim。"
        )
    if vocab <= 0:
        vocab = _first_int(text, "num_classes", "num_labels", default=0)
        if vocab <= 0:
            vocab = _first_int(config, "vocab_size", "num_classes", "num_labels", default=0)
    if vocab <= 0:
        raise HubArchitectureError(
            "UNSUPPORTED_CONFIG",
            "从 config.json 里没有找到 vocab_size；缺少词表规模时无法可靠推导 embedding 与 LM head。",
        )
    if experts > 0 and (active_experts <= 0 or active_experts > experts):
        raise HubArchitectureError(
            "UNSUPPORTED_CONFIG",
            "config.json 中 num_experts_per_tok 必须大于 0 且不能超过路由专家总数。",
        )
    if words := _as_dict(text.get("word_embeddings")):
        hidden = hidden or _first_int(words, "dim", default=0)
    model_type = str(text.get("model_type") or config.get("model_type") or "unknown")
    family = _family(model_type, architectures, experts)
    dtype = str(
        config.get("torch_dtype")
        or config.get("dtype")
        or text.get("torch_dtype")
        or "float32"
    ).replace("torch.", "")
    q_lora = _first_int(text, "q_lora_rank", "q_low_rank_dim", default=0)
    kv_lora = _first_int(text, "kv_lora_rank", "kv_low_rank_dim", default=0)
    o_lora = _first_int(text, "o_lora_rank", "o_low_rank_dim", default=0)
    o_groups = _first_int(text, "o_groups", default=0)
    qk_nope = _first_int(text, "qk_nope_head_dim", default=0)
    qk_rope = _first_int(text, "qk_rope_head_dim", default=0)
    v_head = _first_int(text, "v_head_dim", default=head_dim)
    latent_attention = bool(q_lora or kv_lora or o_lora)
    if latent_attention:
        attention_type = "Latent low-rank attention"
    elif kv_heads and kv_heads < heads:
        attention_type = "Grouped-Query Attention"
    else:
        attention_type = "Multi-Head Attention"
    tied = _first_bool(text, "tie_word_embeddings", default=False)
    sliding_window = _first_int(text, "sliding_window", "window_size", default=0)
    compress_ratios = text.get("compress_ratios")
    quant = config.get("quantization_config")
    quantization: dict[str, Any] | None = None
    if isinstance(quant, dict):
        quantization = {
            "method": quant.get("quant_method"),
            "expert_dtype": quant.get("expert_dtype"),
            "activation_scheme": quant.get("activation_scheme"),
        }
        quantization = {key: value for key, value in quantization.items() if value is not None}
    vision_info = None
    if vision:
        vision_info = {
            "layer_count": _first_int(vision, "num_hidden_layers", "n_layer", default=0),
            "hidden_size": _first_int(vision, "hidden_size", "dim", default=0),
            "attention_heads": _first_int(vision, "num_attention_heads", default=0),
            "intermediate_size": _first_int(vision, "intermediate_size", default=0),
            "patch_size": _first_int(vision, "patch_size", default=0),
            "downsample_ratio": _first_int(vision, "downsample_ratio", default=0),
        }
    return {
        "text": text,
        "vision": vision,
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "vocab": vocab,
        "ffn": ffn,
        "moe_ffn": moe_ffn,
        "experts": experts,
        "active_experts": active_experts,
        "shared": shared,
        "model_type": model_type,
        "family": family,
        "architectures": architectures,
        "dtype": dtype,
        "q_lora": q_lora,
        "kv_lora": kv_lora,
        "o_lora": o_lora,
        "o_groups": o_groups,
        "qk_nope": qk_nope,
        "qk_rope": qk_rope,
        "v_head": v_head,
        "attention_type": attention_type,
        "tied": tied,
        "sliding_window": sliding_window,
        "compress_ratios": compress_ratios if isinstance(compress_ratios, list) else None,
        "quantization": quantization,
        "vision_info": vision_info,
        "nextn_layers": _first_int(text, "num_nextn_predict_layers", default=0),
        "engram_layers": len(text.get("engram_layer_ids") or [])
        if isinstance(text.get("engram_layer_ids"), list)
        else 0,
        "dspark": bool(text.get("dspark_block_size")),
    }


def _attention_parameters(fields: dict[str, Any]) -> int:
    h = fields["hidden"]
    heads = fields["heads"]
    kv_heads = fields["kv_heads"]
    head_dim = fields["head_dim"]
    q_lora = fields["q_lora"]
    kv_lora = fields["kv_lora"]
    qk_nope = fields["qk_nope"]
    qk_rope = fields["qk_rope"]
    v_head = fields["v_head"]
    if q_lora or kv_lora:
        qk_dim = qk_nope + qk_rope if qk_nope else head_dim
        q = (h * q_lora + q_lora * heads * qk_dim) if q_lora else h * heads * qk_dim
        if kv_lora:
            kv = h * (kv_lora + qk_rope) + kv_lora * heads * (qk_nope + v_head)
        else:
            kv = 2 * h * kv_heads * head_dim
        out = h * heads * (v_head if qk_nope else head_dim)
        return q + kv + out
    return h * heads * head_dim * 2 + 2 * h * kv_heads * head_dim


def estimate_parameters(fields: dict[str, Any]) -> dict[str, Any]:
    text = fields["text"]
    h = fields["hidden"]
    layers = fields["layers"]
    experts = fields["experts"]
    shared = fields["shared"]
    active_experts = fields["active_experts"]
    moe_width = fields["moe_ffn"]
    dense_layers = layers
    if experts:
        first_dense = _first_int(text, "first_k_dense_replace", "num_dense_layers", default=0)
        dense_layers = min(layers, max(0, first_dense))
    moe_layers = layers - dense_layers
    attention = _attention_parameters(fields) * layers
    dense_width = fields["ffn"] or moe_width
    dense_ffn = dense_layers * (3 * h * dense_width if dense_width else 0)
    expert_ffn = 0
    shared_ffn = 0
    router = 0
    if experts:
        expert_ffn = moe_layers * experts * 3 * h * moe_width
        shared_ffn = moe_layers * shared * 3 * h * moe_width
        router = moe_layers * h * experts
    norms = layers * 2 * h + h
    embedding = fields["vocab"] * h
    lm_head = 0 if fields["tied"] else fields["vocab"] * h
    vision_params = 0
    vision = fields["vision_info"]
    if vision:
        vh = vision["hidden_size"]
        vl = vision["layer_count"]
        vff = vision["intermediate_size"]
        vision_params = vl * (4 * vh * vh + 2 * vh * vff)
    total = attention + dense_ffn + expert_ffn + shared_ffn + router + norms + embedding + lm_head + vision_params
    active = (
        embedding
        + lm_head
        + norms
        + attention
        + dense_ffn
        + (moe_layers * (shared * 3 * h * moe_width + h * experts) if experts else 0)
        + (moe_layers * active_experts * 3 * h * moe_width if experts else 0)
        + vision_params
    )
    return {
        "total": int(total),
        "active": int(active),
        "breakdown": {
            "embedding": int(embedding),
            "attention": int(attention),
            "dense_ffn": int(dense_ffn),
            "routed_experts": int(expert_ffn),
            "shared_experts": int(shared_ffn),
            "router": int(router),
            "norms": int(norms),
            "lm_head": int(lm_head),
            "vision": int(vision_params),
        },
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
    }


def _vector_dims(name: str, hidden: int) -> TensorSpec:
    return TensorSpec(
        name=name,
        dtype="float32",
        shape=["batch", "sequence", hidden],
        shape_source="declared",
        role="activation",
    )


def _node(
    *,
    node_id: str,
    name: str,
    op_type: str,
    category: str,
    kind: str,
    parent_id: str | None = None,
    inputs: list[TensorSpec] | None = None,
    outputs: list[TensorSpec] | None = None,
    total: int = 0,
    attributes: dict[str, Any] | None = None,
    order: int = 0,
    evidence: str | None = None,
    io_role: str | None = None,
) -> ModelNode:
    metadata: dict[str, Any] = {
        "architecture_source": "config_derived",
        "order_index": order,
    }
    if evidence:
        metadata["evidence"] = evidence
    return ModelNode(
        id=node_id,
        name=name,
        op_type=op_type,
        category=category,
        kind=kind,
        parent_id=parent_id,
        children=[],
        inputs=inputs or [],
        outputs=outputs or [],
        attributes=attributes or {},
        parameters=NodeParameters(total=total, trainable=None, weight_names=[]) if total else None,
        io_role=io_role,
        metadata=metadata,
    )


def build_architecture_ir(snapshot: HubSnapshot, model_id: str, name: str, version: str) -> tuple[ModelIR, dict[str, Any]]:
    fields = _architecture_fields(snapshot.config)
    estimate = estimate_parameters(fields)
    text = fields["text"]
    hidden = fields["hidden"]
    layers = fields["layers"]
    vocab = fields["vocab"]
    dtype = fields["dtype"]
    family = fields["family"]
    experts = fields["experts"]
    active_experts = fields["active_experts"]
    shared = fields["shared"]
    nodes: list[ModelNode] = []
    by_id: dict[str, ModelNode] = {}
    edges: list[ModelEdge] = []
    edge_counter = 0

    def add(node: ModelNode) -> ModelNode:
        nodes.append(node)
        by_id[node.id] = node
        return node

    def link(source: str, target: str, tensor: str) -> None:
        nonlocal edge_counter
        edges.append(
            ModelEdge(
                id=f"derived-edge:{edge_counter}",
                source=source,
                target=target,
                tensor=tensor,
            )
        )
        edge_counter += 1

    def attach(parent: ModelNode, child: ModelNode) -> None:
        add(child)
        parent.children.append(child.id)

    hidden_shape: list[int | str] = ["batch", "sequence", hidden]
    total = estimate["total"]
    breakdown = estimate["breakdown"]

    input_id = "derived:input:input_ids"
    input_spec = TensorSpec(
        name="input_ids",
        dtype="int64",
        shape=["batch", "sequence"],
        shape_source="declared",
        role="input",
    )
    add(_node(node_id=input_id, name="input_ids", op_type="Input", category="input", kind="io",
              outputs=[input_spec], order=0, io_role="input"))
    inputs = [input_spec]

    pixel_input: ModelNode | None = None
    if fields["vision_info"]:
        pixel_spec = TensorSpec(
            name="pixel_values",
            dtype="float32",
            shape=["batch", 3, "image_h", "image_w"],
            shape_source="declared",
            role="input",
        )
        pixel_input = _node(
            node_id="derived:input:pixel_values",
            name="pixel_values",
            op_type="Input",
            category="input",
            kind="io",
            outputs=[pixel_spec],
            order=1,
            io_role="input",
        )
        add(pixel_input)
        inputs.append(pixel_spec)

    embedding_id = "derived:op:token_embedding"
    embedding = add(
        _node(
            node_id=embedding_id,
            name="Token embedding",
            op_type="Embedding",
            category="embedding",
            kind="op",
            inputs=[input_spec],
            outputs=[_vector_dims("token_embeddings", hidden)],
            total=breakdown["embedding"],
            attributes={"vocab_size": vocab, "hidden_size": hidden, "tied": fields["tied"]},
            order=10,
            evidence="来自 config.json 的 vocab_size 与 hidden_size；表权重未下载。",
        )
    )

    vision_node: ModelNode | None = None
    vision_output_id = "derived:op:vision_encoder"
    if fields["vision_info"]:
        vision = fields["vision_info"]
        vision_node = _node(
            node_id=vision_output_id,
            name="Vision encoder",
            op_type="VisionEncoder",
            category="block",
            kind="module",
            inputs=pixel_input.outputs if pixel_input else [],
            outputs=[_vector_dims("vision_tokens", hidden)],
            total=breakdown["vision"],
            attributes=vision,
            order=20,
            evidence="来自 vision_config：视觉 patch encoder。配置推导，未加载权重。",
        )
        add(vision_node)
        patch = _node(
            node_id="derived:vision.patch_embed",
            name="vision_encoder.patch_embed",
            op_type="Conv2d",
            category="linear",
            kind="op",
            parent_id=vision_node.id,
            inputs=pixel_input.outputs if pixel_input else [],
            outputs=[_vector_dims("patch_tokens", hidden)],
            attributes={"patch_size": vision.get("patch_size")},
            order=21,
        )
        blocks = _node(
            node_id="derived:vision.blocks",
            name=f"vision_encoder.blocks ×{vision.get('layer_count', 0)}",
            op_type="TransformerBlock",
            category="block",
            kind="op",
            parent_id=vision_node.id,
            inputs=[_vector_dims("patch_tokens", hidden)],
            outputs=[_vector_dims("vision_tokens", hidden)],
            attributes={"layer_count": vision.get("layer_count"), "hidden_size": vision.get("hidden_size")},
            order=22,
        )
        projector = _node(
            node_id="derived:vision.projector",
            name="vision_encoder.projector",
            op_type="Linear",
            category="linear",
            kind="op",
            parent_id=vision_node.id,
            inputs=[_vector_dims("vision_tokens", hidden)],
            outputs=[_vector_dims("vision_tokens", hidden)],
            order=23,
        )
        attach(vision_node, patch)
        attach(vision_node, blocks)
        attach(vision_node, projector)
        link(patch.id, blocks.id, "patch_tokens")
        link(blocks.id, projector.id, "vision_tokens")
        link(input_id, embedding_id, "input_ids")
        link(pixel_input.id, patch.id, "pixel_values")
    else:
        link(input_id, embedding_id, "input_ids")

    stack_id = "derived:module:decoder_stack"
    stack = add(
        _node(
            node_id=stack_id,
            name=f"Decoder stack ×{layers}",
            op_type="DecoderStack",
            category="block",
            kind="module",
            inputs=[_vector_dims("token_embeddings", hidden)],
            outputs=[_vector_dims("hidden_states", hidden)],
            total=breakdown["attention"] + breakdown["dense_ffn"] + breakdown["routed_experts"]
            + breakdown["shared_experts"] + breakdown["router"] + (breakdown["norms"] - hidden),
            attributes={
                "layer_count": layers,
                "hidden_size": hidden,
                "attention": fields["attention_type"],
                "attention_heads": fields["heads"],
                "kv_heads": fields["kv_heads"],
                "head_dim": fields["head_dim"],
                "experts": experts or None,
                "active_experts": active_experts if experts else None,
                "shared_experts": shared or None,
                "moe_intermediate_size": fields["moe_ffn"] if experts else None,
                "dense_ffn_width": fields["ffn"] or None,
                "repeatable": True,
            },
            order=100,
            evidence=(
                f"由 config.json 的 num_hidden_layers={layers}、hidden_size={hidden} 推导；"
                "单层模板表示，展开后不代表 40 份独立权重。"
            ),
        )
    )

    norm_id = "derived:decoder.input_norm"
    norm = _node(
        node_id=norm_id,
        name="decoder.input_norm",
        op_type="RMSNorm",
        category="normalization",
        kind="op",
        parent_id=stack_id,
        inputs=[_vector_dims("token_embeddings", hidden)],
        outputs=[_vector_dims("normalized", hidden)],
        order=110,
    )
    attention_id = "derived:decoder.attention"
    attention = _node(
        node_id=attention_id,
        name="decoder.attention",
        op_type="Attention",
        category="attention",
        kind="module",
        parent_id=stack_id,
        inputs=[_vector_dims("normalized", hidden)],
        outputs=[_vector_dims("attention_output", hidden)],
        total=breakdown["attention"],
        attributes={
            "kind": fields["attention_type"],
            "heads": fields["heads"],
            "kv_heads": fields["kv_heads"],
            "head_dim": fields["head_dim"],
            "q_lora_rank": fields["q_lora"] or None,
            "kv_lora_rank": fields["kv_lora"] or None,
            "o_lora_rank": fields["o_lora"] or None,
            "sliding_window": fields["sliding_window"] or None,
        },
        order=120,
    )
    attention_add_id = "derived:decoder.attention_add"
    attention_add = _node(
        node_id=attention_add_id,
        name="decoder.attention_add",
        op_type="Add",
        category="elementwise",
        kind="op",
        parent_id=stack_id,
        inputs=[_vector_dims("normalized", hidden), _vector_dims("attention_output", hidden)],
        outputs=[_vector_dims("residual_1", hidden)],
        order=130,
    )
    ffn_norm_id = "derived:decoder.ffn_norm"
    ffn_norm = _node(
        node_id=ffn_norm_id,
        name="decoder.ffn_norm",
        op_type="RMSNorm",
        category="normalization",
        kind="op",
        parent_id=stack_id,
        inputs=[_vector_dims("residual_1", hidden)],
        outputs=[_vector_dims("ffn_input", hidden)],
        order=140,
    )
    ffn_id = "derived:decoder.ffn"
    ffn_total = (
        breakdown["dense_ffn"]
        + breakdown["routed_experts"]
        + breakdown["shared_experts"]
        + breakdown["router"]
    )
    ffn = _node(
        node_id=ffn_id,
        name="decoder.moe" if experts else "decoder.feed_forward",
        op_type="SparseMoEBlock" if experts else "FeedForward",
        category="ffn",
        kind="module" if experts else "op",
        parent_id=stack_id,
        inputs=[_vector_dims("ffn_input", hidden)],
        outputs=[_vector_dims("ffn_output", hidden)],
        total=ffn_total,
        attributes={
            "experts": experts or None,
            "active_experts": active_experts if experts else None,
            "shared_experts": shared or None,
            "moe_intermediate_size": fields["moe_ffn"] if experts else None,
            "intermediate_size": None if experts else fields["ffn"],
        },
        order=150,
    )
    ffn_add_id = "derived:decoder.ffn_add"
    ffn_add = _node(
        node_id=ffn_add_id,
        name="decoder.ffn_add",
        op_type="Add",
        category="elementwise",
        kind="op",
        parent_id=stack_id,
        inputs=[_vector_dims("residual_1", hidden), _vector_dims("ffn_output", hidden)],
        outputs=[_vector_dims("hidden_states", hidden)],
        order=190,
    )

    for child in (norm, attention, attention_add, ffn_norm, ffn, ffn_add):
        attach(stack, child)
    link(embedding_id, norm_id, "token_embeddings")
    link(norm_id, attention_id, "normalized")
    link(attention_id, attention_add_id, "attention_output")
    link(norm_id, attention_add_id, "residual")
    link(attention_add_id, ffn_norm_id, "residual_1")
    link(attention_add_id, ffn_add_id, "residual")
    if experts:
        router = _node(
            node_id="derived:decoder.ffn.router",
            name="decoder.moe.router",
            op_type="TopKRouter",
            category="other",
            kind="op",
            parent_id=ffn_id,
            inputs=[_vector_dims("ffn_input", hidden)],
            outputs=[_vector_dims("routing_weights", hidden)],
            attributes={"experts": experts, "top_k": active_experts},
            order=160,
            total=breakdown["router"],
        )
        routed = _node(
            node_id="derived:decoder.ffn.routed_experts",
            name=f"decoder.moe.routed_experts ×{experts}",
            op_type="Expert",
            category="ffn",
            kind="op",
            parent_id=ffn_id,
            inputs=[_vector_dims("ffn_input", hidden)],
            outputs=[_vector_dims("expert_outputs", hidden)],
            total=breakdown["routed_experts"],
            attributes={"expert_count": experts, "top_k": active_experts},
            order=170,
        )
        merge = _node(
            node_id="derived:decoder.ffn.merge",
            name="decoder.moe.weighted_sum",
            op_type="Add",
            category="elementwise",
            kind="op",
            parent_id=ffn_id,
            inputs=[_vector_dims("expert_outputs", hidden)],
            outputs=[_vector_dims("ffn_output", hidden)],
            order=185,
        )
        attach(ffn, router)
        attach(ffn, routed)
        attach(ffn, merge)
        link(ffn_norm_id, router.id, "ffn_input")
        link(ffn_norm_id, routed.id, "ffn_input")
        link(router.id, routed.id, "routing_weights")
        link(routed.id, merge.id, "expert_outputs")
        if shared:
            shared_node = _node(
                node_id="derived:decoder.ffn.shared_expert",
                name="decoder.moe.shared_expert",
                op_type="Expert",
                category="ffn",
                kind="op",
                parent_id=ffn_id,
                inputs=[_vector_dims("ffn_input", hidden)],
                outputs=[_vector_dims("shared_output", hidden)],
                total=breakdown["shared_experts"],
                attributes={"expert_count": shared},
                order=175,
            )
            attach(ffn, shared_node)
            link(ffn_norm_id, shared_node.id, "ffn_input")
            link(shared_node.id, merge.id, "shared_output")
        link(merge.id, ffn_add_id, "ffn_output")
    else:
        link(ffn_norm_id, ffn_id, "ffn_input")
        link(ffn_id, ffn_add_id, "ffn_output")

    if vision_node is not None:
        link("derived:vision.projector", norm_id, "vision_tokens")

    final_norm_id = "derived:op:final_norm"
    final_norm = add(
        _node(
            node_id=final_norm_id,
            name="Final norm",
            op_type="RMSNorm",
            category="normalization",
            kind="op",
            inputs=[_vector_dims("hidden_states", hidden)],
            outputs=[_vector_dims("final_hidden", hidden)],
            total=hidden,
            order=200,
        )
    )
    link(ffn_add_id, final_norm_id, "hidden_states")

    lm_head_id = "derived:op:lm_head"
    lm_head = add(
        _node(
            node_id=lm_head_id,
            name="LM head",
            op_type="Linear",
            category="linear",
            kind="op",
            inputs=[_vector_dims("final_hidden", hidden)],
            outputs=[TensorSpec(name="logits", dtype=dtype, shape=["batch", "sequence", vocab], shape_source="declared")],
            total=breakdown["lm_head"],
            attributes={"vocab_size": vocab, "tied_embeddings": fields["tied"]},
            order=300,
            evidence="词表投影由 vocab_size × hidden_size 配置估算；未加载权重。",
        )
    )
    link(final_norm_id, lm_head_id, "final_hidden")

    output_id = "derived:io:output"
    output_spec = TensorSpec(
        name="logits",
        dtype=dtype,
        shape=["batch", "sequence", vocab],
        shape_source="declared",
        role="output",
    )
    add(
        _node(
            node_id=output_id,
            name="logits",
            op_type="Output",
            category="output",
            kind="io",
            inputs=[output_spec],
            order=1_000_000_000,
            io_role="output",
        )
    )
    link(lm_head_id, output_id, "logits")
    outputs = [output_spec]

    parameters = [
        ParameterInfo(
            name="estimate.embedding",
            dtype=dtype,
            shape=[breakdown["embedding"]],
            count=breakdown["embedding"],
            consumers=[embedding_id],
        ),
        ParameterInfo(
            name="estimate.decoder.attention",
            dtype=dtype,
            shape=[breakdown["attention"]],
            count=breakdown["attention"],
            consumers=[attention_id],
        ),
        ParameterInfo(
            name="estimate.decoder.ffn",
            dtype=dtype,
            shape=[ffn_total],
            count=ffn_total,
            consumers=[ffn_id],
        ),
        ParameterInfo(
            name="estimate.decoder.norms",
            dtype=dtype,
            shape=[layers * 2 * hidden],
            count=layers * 2 * hidden,
            consumers=[norm_id, ffn_norm_id],
        ),
        ParameterInfo(
            name="estimate.final_norm",
            dtype=dtype,
            shape=[hidden],
            count=hidden,
            consumers=[final_norm_id],
        ),
        ParameterInfo(
            name="estimate.lm_head",
            dtype=dtype,
            shape=[breakdown["lm_head"]],
            count=breakdown["lm_head"],
            consumers=[lm_head_id],
        ),
    ]
    if breakdown["vision"]:
        parameters.append(
            ParameterInfo(
                name="estimate.vision_encoder",
                dtype=dtype,
                shape=[breakdown["vision"]],
                count=breakdown["vision"],
                consumers=["derived:vision.blocks"],
            )
        )
    parameter_total = sum(parameter.count for parameter in parameters)

    summary = ModelSummary(
        node_count=sum(node.kind == "op" for node in nodes),
        module_count=sum(node.kind == "module" for node in nodes),
        edge_count=len(edges),
        parameter_count=len(parameters),
        total_parameters=parameter_total,
        input_count=len(inputs),
        output_count=len(outputs),
    )

    features = []
    if experts:
        features.append(f"MoE · {experts} experts · top-{active_experts}")
    if shared:
        features.append(f"{shared} shared expert{'s' if shared != 1 else ''}")
    features.append(fields["attention_type"])
    if fields["sliding_window"]:
        features.append(f"sliding window {fields['sliding_window']}")
    if fields["compress_ratios"]:
        features.append(f"compressed KV ratios · {len(fields['compress_ratios'])} entries")
    if fields["quantization"]:
        q = fields["quantization"]
        features.append(
            " / ".join(str(value) for value in (q.get("method"), q.get("expert_dtype")) if value)
        )
    if fields["vision_info"]:
        features.append(f"vision tower · {fields['vision_info']['layer_count']} layers")
    if fields["nextn_layers"]:
        features.append(f"next-N draft · {fields['nextn_layers']} layers")
    if fields["engram_layers"]:
        features.append(f"Engram · {fields['engram_layers']} layers")
    if fields["dspark"]:
        features.append("DSpark draft head")

    index_info: dict[str, Any] | None = None
    if snapshot.index is not None:
        weight_map = snapshot.index.get("weight_map")
        metadata = snapshot.index.get("metadata")
        if isinstance(weight_map, dict):
            shards = sorted(set(str(value) for value in weight_map.values()))
            index_info = {
                "filename": snapshot.index_filename,
                "bytes": len(snapshot.index_bytes or b""),
                "tensor_count": len(weight_map),
                "shard_count": len(shards),
                "total_size": metadata.get("total_size") if isinstance(metadata, dict) else None,
            }
    architecture_info = {
        "source_kind": "config_derived",
        "provider": snapshot.provider,
        "repo_id": snapshot.repo_id,
        "revision": snapshot.revision,
        "source_url": snapshot.source_url,
        "resolved_endpoint": snapshot.resolved_endpoint,
        "config_url": snapshot.config_url,
        "family": family,
        "architectures": fields["architectures"],
        "model_type": fields["model_type"],
        "layer_count": layers,
        "hidden_size": hidden,
        "attention_heads": fields["heads"],
        "kv_heads": fields["kv_heads"],
        "head_dim": fields["head_dim"],
        "vocab_size": vocab,
        "intermediate_size": fields["ffn"] or None,
        "moe_intermediate_size": fields["moe_ffn"] if experts else None,
        "expert_count": experts or None,
        "active_experts": active_experts if experts else None,
        "shared_experts": shared or None,
        "attention_type": fields["attention_type"],
        "vision": fields["vision_info"],
        "quantization": fields["quantization"],
        "features": features,
        "parameter_estimate": estimate,
        "weights": {
            "file_count": snapshot.weight_file_count,
            "bytes": snapshot.weight_bytes,
            "downloaded": False,
        },
        "index": index_info,
        "downloaded_files": [name for name in ("config.json", snapshot.index_filename) if name],
        "code_candidates": snapshot.code_candidates,
        "notes": [
            "此图由 config.json 与可选索引推导，不是权重的逐张量解析。",
            "参数为配置公式估算，未读取 safetensors 张量；量化 scale、Engram/DSpark 等专有结构可能未计入估算。",
            "未下载权重或建模代码；动态 Trace 需要可执行的 PyTorch 模型。",
            *snapshot.notes,
        ],
    }

    ir = ModelIR(
        model_id=model_id,
        name=name,
        framework=snapshot.provider,
        format="architecture",
        version=version,
        nodes=nodes,
        edges=edges,
        inputs=inputs,
        outputs=outputs,
        parameters=parameters,
        summary=summary,
        metadata={
            "parser": "hub-config-architecture/0.1",
            "architecture_source": "config_derived",
            "weights_loaded": False,
            "architecture_import": architecture_info,
        },
    )
    return ir, architecture_info
