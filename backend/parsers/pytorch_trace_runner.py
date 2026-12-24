from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from backend.core.errors import ParseFailure
from backend.schemas.trace import TraceRun


logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]


def run_pytorch_trace_isolated(
    *,
    code_path: Path,
    code_filename: str,
    config_path: Path | None,
    weights_path: Path | None,
    model_id: str,
    name: str,
    version: str,
    mode: str,
    traces_dir: Path,
    timeout_seconds: float,
) -> TraceRun:
    """Run one forward pass in a fresh subprocess and return a validated TraceRun.

    Only the subprocess imports the uploaded module. No tensor values are
    included in the result: just shapes, dtypes, call order and timings.
    """

    traces_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".trace-", suffix=".json", dir=traces_dir, delete=False
    ) as handle:
        result_path = Path(handle.name)

    cmd = [
        sys.executable,
        "-m",
        "backend.parsers.pytorch_trace_worker",
        str(code_path),
        str(result_path),
        "--code-filename",
        code_filename,
        "--model-id",
        model_id,
        "--name",
        name,
        "--version",
        version,
        "--mode",
        mode,
    ]
    if config_path is not None:
        cmd.extend(["--config-path", str(config_path)])
    if weights_path is not None:
        cmd.extend(["--weights-path", str(weights_path)])

    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(ROOT_DIR),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    try:
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(code_path.parent),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ParseFailure(
                "TRACE_TIMEOUT",
                f"前向执行超过 {timeout_seconds:g} 秒，已终止。",
            ) from exc

        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error(
                "PyTorch trace worker returned no valid result (code=%s): %s",
                completed.returncode,
                completed.stderr[-2000:],
            )
            raise ParseFailure(
                "TRACE_CRASHED",
                "前向执行进程异常退出，模型可能需要无法满足的依赖或输入。",
            ) from exc
        if not payload.get("ok"):
            error = payload.get("error") or {}
            raise ParseFailure(
                str(error.get("code") or "TRACE_FAILED"),
                str(error.get("message") or "前向执行失败。"),
            )
        try:
            return TraceRun.model_validate(payload["trace"])
        except Exception as exc:
            logger.exception("PyTorch trace worker returned an invalid TraceRun")
            raise ParseFailure(
                "INVALID_TRACE", "前向执行记录不符合 Trace 格式，已拒绝写入。"
            ) from exc
    finally:
        result_path.unlink(missing_ok=True)
