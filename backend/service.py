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
from backend.parsers.runner import parse_onnx_isolated
from backend.repository import ModelRepository, utc_now
from backend.schemas.api import ModelRecord, ParseError, ParseStatus
from backend.schemas.model_ir import ModelIR, ModelSummary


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

    def mark_parsing(self, model_id: str) -> ModelRecord:
        record = self.get_model_or_404(model_id)
        if record.parse_status == "parsing":
            return record
        updated = self.repository.set_parse_state(model_id, "parsing")
        if updated is None:
            raise ApiError(404, "MODEL_NOT_FOUND", "找不到该模型，可能已被删除。")
        return updated

    def parse_model(self, model_id: str) -> None:
        """Parse a model in the background. Safe to call after the model is deleted."""

        record = self.repository.get(model_id)
        if record is None:
            return
        model_path = self.settings.model_dir(model_id) / "model.onnx"
        logger.info("parse_start model_id=%s size=%s", model_id, record.file_size)
        try:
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
