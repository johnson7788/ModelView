from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import UploadFile

from backend.core.config import Settings
from backend.core.errors import ApiError, ParseFailure
from backend.example_catalog import EXAMPLE_BY_SLUG, EXAMPLE_SPECS, ExampleSpec, examples_root
from backend.hub_architecture import (
    HubArchitectureError,
    HubSnapshot,
    build_architecture_ir,
    fetch_hub_snapshot,
)
from backend.parsers.pytorch_analysis import estimate_flops
from backend.parsers.pytorch_runner import parse_pytorch_isolated
from backend.parsers.pytorch_trace_runner import run_pytorch_trace_isolated
from backend.parsers.runner import parse_onnx_isolated
from backend.repository import ModelRepository, utc_now
from backend.schemas.api import (
    ArchitectureImportRequest,
    ExampleSummary,
    ModelArtifact,
    ModelRecord,
    ParseError,
    ParseStatus,
)
from backend.schemas.model_ir import ModelIR, ModelSummary
from backend.schemas.trace import TraceRun, TraceSummary


logger = logging.getLogger(__name__)


def _clean_text(value: str | None, fallback: str, limit: int) -> str:
    cleaned = "".join(char for char in (value or "") if char.isprintable()).strip()
    return (cleaned or fallback)[:limit]


class ModelService:
    """Coordinates upload storage, isolated parsing and model state transitions."""

    def __init__(self, settings: Settings, repository: ModelRepository):
        self.settings = settings
        self.repository = repository
        self._state_lock = threading.RLock()

    def list_models(self) -> list[ModelRecord]:
        return self.repository.list()

    def list_examples(self) -> list[ExampleSummary]:
        summaries: list[ExampleSummary] = []
        for spec in EXAMPLE_SPECS:
            existing = self.repository.get(spec.model_id)
            summaries.append(
                ExampleSummary(
                    slug=spec.slug,
                    name=spec.name,
                    version=spec.version,
                    format=spec.format,
                    description=spec.description,
                    highlights=list(spec.highlights),
                    summary=spec.summary,
                    trace_supported=spec.trace_supported,
                    imported_model_id=existing.id if existing else None,
                    imported_parse_status=existing.parse_status if existing else None,
                )
            )
        return summaries

    def import_example(self, slug: str) -> ModelRecord:
        """Copy a bundled example into the data directory as a normal model.

        The deterministic id makes repeated clicks idempotent: the existing
        record is returned instead of creating duplicate archive entries.
        """

        spec = EXAMPLE_BY_SLUG.get(slug)
        if spec is None:
            raise ApiError(404, "EXAMPLE_NOT_FOUND", "找不到这个内置示例。")

        existing = self.repository.get(spec.model_id)
        if existing is not None:
            return existing

        example_dir = (examples_root() / spec.folder).resolve()
        files = self._example_files(spec)
        missing = [name for name, _, _ in files if not (example_dir / name).is_file()]
        if missing:
            raise ApiError(
                500,
                "EXAMPLE_SOURCE_MISSING",
                f"内置示例文件不完整，缺少：{', '.join(missing)}。",
            )

        model_dir = self.settings.model_dir(spec.model_id)
        if model_dir.exists():
            # No record references this deterministic example directory; it is
            # safe to rebuild it (for example after an interrupted first copy).
            shutil.rmtree(model_dir)
        model_dir.mkdir(parents=True, exist_ok=False)

        artifacts: list[ModelArtifact] = []
        digest = hashlib.sha256()
        total_size = 0
        try:
            for source_name, target_name, role in files:
                source_path = (example_dir / source_name).resolve()
                if example_dir not in source_path.parents:
                    raise ApiError(500, "EXAMPLE_SOURCE_MISSING", "内置示例路径无效。")
                target_path = model_dir / target_name
                shutil.copyfile(source_path, target_path)
                size = target_path.stat().st_size
                total_size += size
                if total_size > self.settings.max_upload_bytes:
                    raise ApiError(413, "FILE_TOO_LARGE", "内置示例超过上传大小上限。")
                artifacts.append(
                    ModelArtifact(role=role, filename=source_name, size=size)
                )
                with target_path.open("rb") as handle:
                    while chunk := handle.read(1024 * 1024):
                        digest.update(chunk)

            now = utc_now()
            record = ModelRecord(
                id=spec.model_id,
                name=spec.name,
                version=spec.version,
                format=spec.format,
                original_filename=spec.original_filename,
                file_size=total_size,
                sha256=digest.hexdigest(),
                created_at=now,
                updated_at=now,
                parse_status="uploaded",
                artifacts=artifacts,
            )
            return self.repository.create(record)
        except Exception:
            shutil.rmtree(model_dir, ignore_errors=True)
            raise

    @staticmethod
    def _example_files(spec: ExampleSpec) -> list[tuple[str, str, str]]:
        if spec.format == "onnx":
            return [(spec.original_filename, "model.onnx", "model")]
        return [
            ("model.py", "model.py", "code"),
            ("config.json", "config.json", "config"),
            ("weights.safetensors", "weights.safetensors", "weights"),
        ]

    def get_model_or_404(self, model_id: str) -> ModelRecord:
        record = self.repository.get(model_id)
        if record is None:
            raise ApiError(404, "MODEL_NOT_FOUND", "找不到该模型，可能已被删除。")
        return record

    async def save_upload(
        self, upload: UploadFile, name: str | None, version: str | None
    ) -> ModelRecord:
        original_filename = Path(upload.filename or "model.onnx").name[:255]
        if Path(original_filename).suffix.lower() != ".onnx":
            raise ApiError(
                400, "UNSUPPORTED_FORMAT", "V0.1 仅支持上传 .onnx 模型文件。"
            )
        display_name = _clean_text(name, Path(original_filename).stem or "未命名模型", 120)
        display_version = _clean_text(version, "v1", 40)

        model_id = uuid.uuid4().hex[:12]
        model_dir = self.settings.model_dir(model_id)
        temp_path = model_dir / ".uploading.tmp"
        target_path = model_dir / "model.onnx"
        model_dir.mkdir(parents=True, exist_ok=False)

        size = 0
        digest = hashlib.sha256()
        try:
            with temp_path.open("wb") as handle:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > self.settings.max_upload_bytes:
                        limit_mb = self.settings.max_upload_bytes // (1024 * 1024)
                        raise ApiError(
                            413,
                            "FILE_TOO_LARGE",
                            f"文件超过上传大小上限（{limit_mb} MB）。",
                        )
                    handle.write(chunk)
                    digest.update(chunk)
            if size == 0:
                raise ApiError(400, "EMPTY_FILE", "上传的文件为空。")
            os.replace(temp_path, target_path)
            now = utc_now()
            record = ModelRecord(
                id=model_id,
                name=display_name,
                version=display_version,
                format="onnx",
                original_filename=original_filename,
                file_size=size,
                sha256=digest.hexdigest(),
                created_at=now,
                updated_at=now,
                parse_status="uploaded",
                artifacts=[
                    ModelArtifact(
                        role="model", filename=original_filename, size=size
                    )
                ],
            )
            try:
                return self.repository.create(record)
            except Exception:
                shutil.rmtree(model_dir, ignore_errors=True)
                raise
        except Exception:
            temp_path.unlink(missing_ok=True)
            # Keep an existing uploaded model if a later repository error is handled;
            # only remove a directory that never became a complete record.
            if self.repository.get(model_id) is None:
                shutil.rmtree(model_dir, ignore_errors=True)
            raise
        finally:
            await upload.close()

    async def save_pytorch_upload(
        self,
        code: UploadFile | None,
        config: UploadFile | None,
        weights: UploadFile | None,
        name: str | None,
        version: str | None,
    ) -> ModelRecord:
        """Store PyTorch code, config and weights separately and keep a manifest.

        Uploaded Python is never imported in this API process. The parse step
        starts a dedicated worker subprocess; weight files are only read with
        ``weights_only=True`` or the tensor-only Safetensors reader.
        """

        uploads = [file for file in (code, config, weights) if file is not None]
        try:
            if code is None:
                if weights is not None:
                    raise ApiError(
                        422,
                        "ARCHITECTURE_REQUIRED",
                        "只收到权重文件。请补充模型代码 .py（可选 config.json）后再上传；"
                        "仅有权重无法确定网络架构。",
                    )
                if config is not None:
                    raise ApiError(422, "CODE_REQUIRED", "请同时提供 .py 模型代码文件。")
                raise ApiError(400, "EMPTY_UPLOAD", "没有收到模型文件。")

            code_name = Path(code.filename or "model.py").name[:255]
            if Path(code_name).suffix.lower() != ".py":
                raise ApiError(400, "UNSUPPORTED_CODE_FORMAT", "模型代码必须是 .py 文件。")
            config_name = Path(config.filename or "config.json").name[:255] if config else None
            if config_name is not None and Path(config_name).suffix.lower() != ".json":
                raise ApiError(400, "UNSUPPORTED_CONFIG_FORMAT", "配置文件必须是 .json 文件。")
            weights_name = Path(weights.filename or "").name[:255] if weights else None
            weights_ext = Path(weights_name).suffix.lower() if weights_name else ""
            if weights_name is not None and weights_ext not in {".safetensors", ".pt"}:
                raise ApiError(
                    400, "UNSUPPORTED_WEIGHTS_FORMAT", "权重仅支持 .safetensors 或 .pt。"
                )

            display_name = _clean_text(name, Path(code_name).stem or "未命名模型", 120)
            display_version = _clean_text(version, "v1", 40)
            model_id = uuid.uuid4().hex[:12]
            model_dir = self.settings.model_dir(model_id)
            model_dir.mkdir(parents=True, exist_ok=False)
            artifacts: list[ModelArtifact] = []
            total_size = 0
            stored_paths: list[Path] = []
            try:
                code_size = await self._write_upload(code, model_dir / "model.py", 0)
                total_size += code_size
                stored_paths.append(model_dir / "model.py")
                artifacts.append(ModelArtifact(role="code", filename=code_name, size=code_size))
                if config is not None:
                    config_size = await self._write_upload(config, model_dir / "config.json", total_size)
                    total_size += config_size
                    stored_paths.append(model_dir / "config.json")
                    artifacts.append(
                        ModelArtifact(role="config", filename=config_name or "config.json", size=config_size)
                    )
                if weights is not None:
                    weights_stored = (
                        "weights.safetensors" if weights_ext == ".safetensors" else "weights.pt"
                    )
                    weights_size = await self._write_upload(
                        weights, model_dir / weights_stored, total_size
                    )
                    total_size += weights_size
                    stored_paths.append(model_dir / weights_stored)
                    artifacts.append(
                        ModelArtifact(role="weights", filename=weights_name or weights_stored, size=weights_size)
                    )
                digest = hashlib.sha256()
                for stored_path in stored_paths:
                    with stored_path.open("rb") as handle:
                        while hash_chunk := handle.read(1024 * 1024):
                            digest.update(hash_chunk)
                now = utc_now()
                record = ModelRecord(
                    id=model_id,
                    name=display_name,
                    version=display_version,
                    format="pytorch",
                    original_filename=code_name,
                    file_size=total_size,
                    sha256=digest.hexdigest(),
                    created_at=now,
                    updated_at=now,
                    parse_status="uploaded",
                    artifacts=artifacts,
                )
                try:
                    return self.repository.create(record)
                except Exception:
                    shutil.rmtree(model_dir, ignore_errors=True)
                    raise
            except Exception:
                if self.repository.get(model_id) is None:
                    shutil.rmtree(model_dir, ignore_errors=True)
                raise
        finally:
            for upload in uploads:
                await upload.close()

    def import_hub_architecture(self, payload: ArchitectureImportRequest) -> ModelRecord:
        """Build a config-derived logical graph without downloading model weights."""

        try:
            snapshot = fetch_hub_snapshot(
                payload.reference,
                provider=payload.provider,
                timeout=self.settings.hub_timeout_seconds,
                max_metadata_bytes=self.settings.hub_max_metadata_bytes,
                hf_endpoints=self.settings.hub_hf_endpoints,
                modelscope_endpoint=self.settings.hub_modelscope_endpoint,
            )
        except HubArchitectureError as exc:
            raise ApiError(exc.status_code, exc.code, exc.message) from exc

        with self._state_lock:
            return self._store_hub_snapshot(snapshot)

    def _store_hub_snapshot(self, snapshot: HubSnapshot) -> ModelRecord:
        """Persist one fetched snapshot; the caller holds the state lock."""

        config_digest = hashlib.sha256(snapshot.config_bytes).hexdigest()
        model_id = "arch-" + hashlib.sha256(
            f"{snapshot.provider}:{snapshot.repo_id}:{config_digest}".encode()
        ).hexdigest()[:12]
        ir_path = self.settings.model_dir(model_id) / "ir.json"
        existing = self.repository.get(model_id)
        if existing is not None and ir_path.is_file():
            return existing
        if existing is not None:
            self.delete_model(model_id)

        name = snapshot.repo_id.rsplit("/", 1)[-1].strip()[:120] or snapshot.repo_id
        try:
            ir, _architecture_info = build_architecture_ir(snapshot, model_id, name, "config")
        except HubArchitectureError as exc:
            raise ApiError(exc.status_code, exc.code, exc.message) from exc

        model_dir = self.settings.model_dir(model_id)
        if model_dir.exists():
            # The deterministic id has no usable record (for example after a
            # crash between mkdir and INSERT). It is safe to rebuild it.
            root = self.settings.models_dir.resolve()
            target = model_dir.resolve()
            if target.parent != root:
                raise ApiError(500, "INVALID_STORAGE_PATH", "模型存储路径异常，已拒绝覆盖。")
            shutil.rmtree(target)
        model_dir.mkdir(parents=True, exist_ok=False)
        try:
            content_files: list[tuple[str, bytes, str, str]] = [
                ("config.json", snapshot.config_bytes, "config", "config.json")
            ]
            if snapshot.index_bytes is not None:
                content_files.append(
                    (
                        "weights-index.json",
                        snapshot.index_bytes,
                        "index",
                        snapshot.index_filename or "model.safetensors.index.json",
                    )
                )
            artifacts: list[ModelArtifact] = []
            digest = hashlib.sha256()
            total_size = 0
            for stored_name, content, role, source_name in content_files:
                (model_dir / stored_name).write_bytes(content)
                digest.update(content)
                total_size += len(content)
                artifacts.append(
                    ModelArtifact(role=role, filename=source_name, size=len(content))
                )
            (model_dir / "ir.json").write_text(ir.model_dump_json(indent=2), encoding="utf-8")
            now = utc_now()
            record = ModelRecord(
                id=model_id,
                name=name,
                version="config",
                format="architecture",
                original_filename=snapshot.repo_id,
                file_size=total_size,
                sha256=digest.hexdigest(),
                created_at=now,
                updated_at=now,
                parse_status="parsed",
                artifacts=artifacts,
                summary=ir.summary,
            )
            return self.repository.create(record)
        except Exception:
            shutil.rmtree(model_dir, ignore_errors=True)
            raise

    async def _write_upload(self, upload: UploadFile, target: Path, already_written: int) -> int:
        """Stream one upload while enforcing the shared per-model size budget."""
        size = 0
        with target.open("wb") as handle:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if already_written + size > self.settings.max_upload_bytes:
                    limit_mb = self.settings.max_upload_bytes // (1024 * 1024)
                    raise ApiError(
                        413, "FILE_TOO_LARGE", f"模型文件总大小超过上传大小上限（{limit_mb} MB）。"
                    )
                handle.write(chunk)
        if size == 0:
            raise ApiError(400, "EMPTY_FILE", "上传的文件为空。")
        return size

    def mark_parsing(self, model_id: str) -> ModelRecord:
        record = self.get_model_or_404(model_id)
        if record.parse_status == "parsing":
            return record
        updated = self.repository.set_parse_state(model_id, "parsing")
        if updated is None:
            raise ApiError(404, "MODEL_NOT_FOUND", "找不到该模型，可能已被删除。")
        return updated

    def begin_parse(self, model_id: str) -> tuple[ModelRecord, bool]:
        """Atomically claim the parse job so one model is never queued twice."""

        with self._state_lock:
            record = self.get_model_or_404(model_id)
            if record.format == "architecture" and record.parse_status == "parsed":
                return record, False
            if record.parse_status == "parsing":
                return record, False
            return self.mark_parsing(model_id), True

    def recover_interrupted_parses(self) -> int:
        """Release parse jobs orphaned by a previous process shutdown."""

        parse_error = ParseError(
            code="PARSE_INTERRUPTED",
            message="服务重启导致解析中断，请点击重试继续解析。",
        )
        count = 0
        with self._state_lock:
            for record in self.repository.list():
                if record.parse_status == "parsing":
                    self.repository.set_parse_state(record.id, "failed", parse_error=parse_error)
                    count += 1
        return count

    def parse_model(self, model_id: str) -> None:
        """Parse a model in the background. Safe to call after the model is deleted."""

        record = self.repository.get(model_id)
        if record is None:
            return
        if record.format == "architecture":
            return
        model_dir = self.settings.model_dir(model_id)
        logger.info("parse_start model_id=%s size=%s", model_id, record.file_size)
        try:
            if record.format == "pytorch":
                code_path = model_dir / "model.py"
                if not code_path.is_file():
                    raise ParseFailure("MODEL_FILE_MISSING", "PyTorch 模型代码已不存在，请重新上传。")
                config_path = model_dir / "config.json"
                weights_path = next(
                    (
                        path
                        for path in (model_dir / "weights.safetensors", model_dir / "weights.pt")
                        if path.is_file()
                    ),
                    None,
                )
                code_artifact = next(
                    (artifact for artifact in record.artifacts if artifact.role == "code"), None
                )
                ir = parse_pytorch_isolated(
                    code_path=code_path,
                    code_filename=code_artifact.filename if code_artifact else record.original_filename,
                    config_path=config_path if config_path.is_file() else None,
                    weights_path=weights_path,
                    model_id=model_id,
                    name=record.name,
                    version=record.version,
                    max_nodes=self.settings.max_ir_nodes,
                    timeout_seconds=self.settings.parse_timeout_seconds,
                )
            else:
                model_path = model_dir / "model.onnx"
                if not model_path.is_file():
                    raise ParseFailure("MODEL_FILE_MISSING", "模型文件已不存在，请重新上传。")
                ir = parse_onnx_isolated(
                    model_path=model_path,
                    model_id=model_id,
                    name=record.name,
                    version=record.version,
                    max_nodes=self.settings.max_ir_nodes,
                    timeout_seconds=self.settings.parse_timeout_seconds,
                )
        except ParseFailure as exc:
            logger.warning(
                "parse_failed model_id=%s code=%s message=%s",
                model_id,
                exc.code,
                exc.message,
            )
            self.repository.set_parse_state(
                model_id,
                "failed",
                parse_error=ParseError(code=exc.code, message=exc.message),
            )
            return
        except Exception:
            logger.exception("parse_failed_unexpected model_id=%s", model_id)
            self.repository.set_parse_state(
                model_id,
                "failed",
                parse_error=ParseError(
                    code="INTERNAL_PARSE_ERROR",
                    message="服务端解析时发生意外错误，请查看服务日志后重试。",
                ),
            )
            return

        with self._state_lock:
            current = self.repository.get(model_id)
            if current is None:
                logger.info("parse_discarded_deleted model_id=%s", model_id)
                return
            model_dir = self.settings.model_dir(model_id)
            temp_ir_path = model_dir / ".ir.json.tmp"
            ir_path = model_dir / "ir.json"
            try:
                temp_ir_path.write_text(
                    json.dumps(ir.model_dump(mode="json"), ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(temp_ir_path, ir_path)
            except OSError:
                logger.exception("parse_ir_write_failed model_id=%s", model_id)
                temp_ir_path.unlink(missing_ok=True)
                self.repository.set_parse_state(
                    model_id,
                    "failed",
                    parse_error=ParseError(
                        code="IR_WRITE_FAILED", message="无法保存解析结果，请检查磁盘空间后重试。"
                    ),
                )
                return
            self.repository.set_parse_state(model_id, "parsed", summary=ir.summary)
            logger.info(
                "parse_done model_id=%s nodes=%s modules=%s params=%s",
                model_id,
                ir.summary.node_count,
                ir.summary.module_count,
                ir.summary.total_parameters,
            )

    def get_ir_or_409(self, model_id: str) -> ModelIR:
        record = self.get_model_or_404(model_id)
        if record.parse_status != "parsed":
            if record.parse_status == "failed" and record.parse_error:
                raise ApiError(
                    409,
                    "MODEL_PARSE_FAILED",
                    record.parse_error.message,
                )
            raise ApiError(
                409,
                "IR_NOT_READY",
                "模型结构尚未解析完成，请等待解析结束后重试。",
            )
        ir_path = self.settings.model_dir(model_id) / "ir.json"
        if not ir_path.is_file():
            raise ApiError(
                409, "IR_MISSING", "模型结构文件缺失，请重新解析该模型。"
            )
        try:
            return ModelIR.model_validate_json(ir_path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("ir_read_failed model_id=%s", model_id)
            raise ApiError(500, "IR_CORRUPTED", "模型结构文件损坏，请重新解析。")

    def delete_model(self, model_id: str) -> None:
        with self._state_lock:
            record = self.repository.get(model_id)
            if record is None:
                raise ApiError(404, "MODEL_NOT_FOUND", "找不到该模型，可能已被删除。")
            model_dir = self.settings.model_dir(model_id).resolve()
            root = self.settings.models_dir.resolve()
            if model_dir.parent != root:
                raise ApiError(500, "INVALID_STORAGE_PATH", "模型存储路径异常，已拒绝删除。")
            self.repository.delete(model_id)
            shutil.rmtree(model_dir, ignore_errors=True)

    def get_source_or_404(self, model_id: str) -> dict:
        record = self.get_model_or_404(model_id)
        code_artifact = next(
            (artifact for artifact in record.artifacts if artifact.role == "code"), None
        )
        code_path = self.settings.model_dir(model_id) / "model.py"
        if code_artifact is None or not code_path.is_file():
            if record.format == "architecture":
                raise ApiError(
                    404,
                    "SOURCE_NOT_AVAILABLE",
                    "配置推导图来自 config.json，没有可查看的模型源码。",
                )
            raise ApiError(
                404,
                "SOURCE_NOT_AVAILABLE",
                "该模型没有可查看的源码映射（ONNX 模型不包含 Python 源码）。",
            )
        try:
            content = code_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            raise ApiError(500, "SOURCE_READ_FAILED", "模型源码文件无法读取。")
        return {
            "files": [
                {
                    "path": code_artifact.filename,
                    "language": "python",
                    "content": content,
                }
            ]
        }

    def run_forward_trace(self, model_id: str, mode: str = "inference") -> TraceRun:
        """Run one real isolated forward pass and persist its shape/timing trace."""

        record = self.get_model_or_404(model_id)
        if record.parse_status != "parsed":
            raise ApiError(409, "MODEL_NOT_PARSED", "模型尚未解析完成，不能执行前向。")
        if record.format != "pytorch":
            if record.format == "architecture":
                raise ApiError(
                    422,
                    "TRACE_UNSUPPORTED_FORMAT",
                    "配置推导图没有下载权重，不能运行真实前向 Trace。请导入可执行的 PyTorch 模型。",
                )
            raise ApiError(
                422,
                "TRACE_UNSUPPORTED_FORMAT",
                "真实前向执行目前仅支持 PyTorch 模型；ONNX 模型仍可使用结构演示。",
            )
        if mode != "inference":
            raise ApiError(422, "TRACE_MODE_UNSUPPORTED", "当前仅支持 inference 运行模式。")

        model_dir = self.settings.model_dir(model_id)
        code_path = model_dir / "model.py"
        if not code_path.is_file():
            raise ApiError(409, "MODEL_FILE_MISSING", "PyTorch 模型代码已不存在，请重新上传。")
        config_path = model_dir / "config.json"
        weights_path = next(
            (
                path
                for path in (model_dir / "weights.safetensors", model_dir / "weights.pt")
                if path.is_file()
            ),
            None,
        )
        code_artifact = next(
            (artifact for artifact in record.artifacts if artifact.role == "code"), None
        )
        try:
            trace = run_pytorch_trace_isolated(
                code_path=code_path,
                code_filename=code_artifact.filename if code_artifact else record.original_filename,
                config_path=config_path if config_path.is_file() else None,
                weights_path=weights_path,
                model_id=model_id,
                name=record.name,
                version=record.version,
                mode=mode,
                traces_dir=model_dir / "traces",
                timeout_seconds=self.settings.parse_timeout_seconds,
            )
        except ParseFailure as exc:
            logger.warning(
                "trace_failed model_id=%s code=%s message=%s",
                model_id,
                exc.code,
                exc.message,
            )
            raise ApiError(422, exc.code, exc.message) from exc

        # The compute estimate is derived from the real leaf event shapes and
        # the static IR (for Conv weight shapes); it never replaces measured data.
        if trace.status == "completed":
            trace.flops_estimate = estimate_flops(trace, self.get_ir_or_409(model_id))

        traces_dir = model_dir / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        target = traces_dir / f"{trace.id}.json"
        temp = traces_dir / f".{trace.id}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            temp.write_text(
                json.dumps(trace.model_dump(mode="json"), ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(temp, target)
        except OSError:
            temp.unlink(missing_ok=True)
            raise ApiError(500, "TRACE_WRITE_FAILED", "无法保存前向执行记录，请检查磁盘空间。")
        logger.info(
            "trace_done model_id=%s trace_id=%s events=%s duration_ms=%s status=%s",
            model_id,
            trace.id,
            trace.event_count,
            trace.duration_ms,
            trace.status,
        )
        return trace

    def list_traces(self, model_id: str) -> list[TraceSummary]:
        self.get_model_or_404(model_id)
        traces_dir = self.settings.model_dir(model_id) / "traces"
        if not traces_dir.is_dir():
            return []
        summaries: list[TraceSummary] = []
        for path in traces_dir.glob("*.json"):
            try:
                trace = TraceRun.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("trace_read_failed model_id=%s file=%s", model_id, path.name)
                continue
            summaries.append(_trace_summary(trace))
        summaries.sort(key=lambda item: (item.created_at, item.id), reverse=True)
        return summaries

    def get_trace_or_404(self, model_id: str, trace_id: str) -> TraceRun:
        self.get_model_or_404(model_id)
        if not trace_id or any(char not in "0123456789abcdef" for char in trace_id):
            raise ApiError(404, "TRACE_NOT_FOUND", "找不到该前向执行记录。")
        path = self.settings.model_dir(model_id) / "traces" / f"{trace_id}.json"
        if not path.is_file():
            raise ApiError(404, "TRACE_NOT_FOUND", "找不到该前向执行记录。")
        try:
            return TraceRun.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("trace_read_failed model_id=%s trace_id=%s", model_id, trace_id)
            raise ApiError(500, "TRACE_CORRUPTED", "前向执行记录已损坏，请重新运行。")


def _trace_summary(trace: TraceRun) -> TraceSummary:
    return TraceSummary(
        id=trace.id,
        model_id=trace.model_id,
        model_name=trace.model_name,
        model_version=trace.model_version,
        format=trace.format,
        mode=trace.mode,
        input_source=trace.input_source,
        status=trace.status,
        created_at=trace.created_at,
        duration_ms=trace.duration_ms,
        event_count=trace.event_count,
        error=trace.error,
    )
