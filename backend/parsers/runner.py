from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from backend.core.errors import ParseFailure
from backend.schemas.model_ir import ModelIR
from backend.schemas.validation import validate_model_ir


logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]


def parse_onnx_isolated(
    *,
    model_path: Path,
    model_id: str,
    name: str,
    version: str,
    max_nodes: int,
    timeout_seconds: float,
) -> ModelIR:
    """Run the ONNX parser in a fresh subprocess with a wall-clock limit.

    The worker has a clean environment and never receives a Python object from the
    uploader. ONNX parsing is data-only, but process isolation also contains native
    parser crashes and runaway models.
    """

    model_path = Path(model_path)
    with tempfile.NamedTemporaryFile(
        prefix=".parse-", suffix=".json", dir=model_path.parent, delete=False
    ) as handle:
        result_path = Path(handle.name)

    cmd = [
        sys.executable,
        "-m",
        "backend.parsers.onnx_worker",
        str(model_path),
        str(result_path),
        model_id,
        name,
        version,
        str(max_nodes),
    ]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT_DIR),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
    }

    try:
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ParseFailure(
                "PARSE_TIMEOUT",
                f"模型解析超过 {timeout_seconds:g} 秒，已终止。请检查模型是否过大或包含复杂子图。",
            ) from exc

        raw = ""
        try:
            raw = result_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error(
                "ONNX worker returned no valid result (code=%s): %s",
                completed.returncode,
                completed.stderr[-2000:],
            )
            raise ParseFailure(
                "PARSE_CRASHED",
                "解析进程异常退出，模型文件可能已损坏或包含不受支持的算子。",
            ) from exc

        if not payload.get("ok"):
            error = payload.get("error") or {}
            raise ParseFailure(
                str(error.get("code") or "PARSE_FAILED"),
                str(error.get("message") or "模型解析失败。"),
            )

        try:
            ir = ModelIR.model_validate(payload["ir"])
            validate_model_ir(ir)
            return ir
        except Exception as exc:
            logger.exception("ONNX worker returned an invalid Model IR")
            raise ParseFailure(
                "INVALID_IR", "解析结果不符合统一的 Model IR 格式，已拒绝写入。"
            ) from exc
    finally:
        result_path.unlink(missing_ok=True)
