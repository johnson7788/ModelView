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


def parse_pytorch_isolated(
    *,
    code_path: Path,
    code_filename: str,
    config_path: Path | None,
    weights_path: Path | None,
    model_id: str,
    name: str,
    version: str,
    max_nodes: int,
    timeout_seconds: float,
) -> ModelIR:
    """Run uploaded Python + weights only inside a fresh worker subprocess.

    The API process never imports the uploaded module and never unpickles it.
    The worker uses ``torch.load(..., weights_only=True)`` for ``.pt`` files and
    ``safetensors.torch.load_file`` for Safetensors. This process boundary is
    not a full OS sandbox; public deployments still need a networkless container.
    """

    code_path = Path(code_path)
    with tempfile.NamedTemporaryFile(
        prefix=".parse-pytorch-", suffix=".json", dir=code_path.parent, delete=False
    ) as handle:
        result_path = Path(handle.name)

    cmd = [
        sys.executable,
        "-m",
        "backend.parsers.pytorch_worker",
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
        "--max-nodes",
        str(max_nodes),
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
                "PARSE_TIMEOUT",
                f"PyTorch 解析超过 {timeout_seconds:g} 秒，已终止。请检查模型代码或缩小模型。",
            ) from exc

        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error(
                "PyTorch worker returned no valid result (code=%s): %s",
                completed.returncode,
                completed.stderr[-2000:],
            )
            raise ParseFailure(
                "PARSE_CRASHED",
                "PyTorch 解析进程异常退出，模型代码可能需要无法满足的依赖或包含不支持的语法。",
            ) from exc

        if not payload.get("ok"):
            error = payload.get("error") or {}
            raise ParseFailure(
                str(error.get("code") or "PYTORCH_PARSE_FAILED"),
                str(error.get("message") or "PyTorch 模型解析失败。"),
            )

        try:
            ir = ModelIR.model_validate(payload["ir"])
            validate_model_ir(ir)
            return ir
        except Exception as exc:
            logger.exception("PyTorch worker returned an invalid Model IR")
            raise ParseFailure(
                "INVALID_IR", "PyTorch 解析结果不符合统一的 Model IR 格式，已拒绝写入。"
            ) from exc
    finally:
        result_path.unlink(missing_ok=True)
