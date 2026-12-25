from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import torch

from backend.core.errors import ParseFailure
from backend.parsers.pytorch_trace import collect_forward_trace
from backend.parsers.pytorch_worker import (
    _example_inputs,
    _instantiate,
    _load_config,
    _read_weights,
)


def _write_result(result_path: Path, payload: dict) -> None:
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated PyTorch forward trace worker")
    parser.add_argument("code_path")
    parser.add_argument("result_path")
    parser.add_argument("--code-filename", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--mode", default="inference")
    args = parser.parse_args()
    result_path = Path(args.result_path)

    try:
        torch.set_num_threads(1)
        code_path = Path(args.code_path).resolve()
        config = _load_config(Path(args.config_path) if args.config_path else None)
        sys.path.insert(0, str(code_path.parent))
        spec = importlib.util.spec_from_file_location("modelview_trace_model", code_path)
        if spec is None or spec.loader is None:
            raise ParseFailure("PYTORCH_CODE_INVALID", "无法加载 Python 模型代码。")
        module = importlib.util.module_from_spec(spec)
        sys.modules["modelview_trace_model"] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ParseFailure(
                "PYTORCH_CODE_IMPORT_FAILED", f"导入模型代码失败：{str(exc)[:400]}"
            ) from exc
        model, _entrypoint = _instantiate(module, config)
        warnings: list[dict[str, str]] = []
        if args.weights_path:
            state = _read_weights(Path(args.weights_path))
            try:
                result = model.load_state_dict(state, strict=False)
                if result.missing_keys or result.unexpected_keys:
                    warnings.append(
                        {
                            "code": "WEIGHTS_PARTIAL",
                            "message": (
                                f"权重与模型仅部分匹配：缺 {len(result.missing_keys)} 项，"
                                f"多 {len(result.unexpected_keys)} 项。"
                            ),
                        }
                    )
            except Exception as exc:
                warnings.append(
                    {
                        "code": "WEIGHTS_NOT_APPLIED",
                        "message": f"权重未应用到模型（架构可能不匹配）：{str(exc)[:260]}",
                    }
                )
        inputs = _example_inputs(module, config, warnings)
        if inputs is None:
            raise ParseFailure(
                "TRACE_INPUT_REQUIRED",
                "该模型没有可用的 example_inputs()，无法构造前向输入。",
            )
        if args.mode != "inference":
            raise ParseFailure("TRACE_MODE_UNSUPPORTED", "当前仅支持 inference 运行模式。")
        trace = collect_forward_trace(
            model,
            inputs,
            model_id=args.model_id,
            model_name=args.name,
            model_version=args.version,
            mode=args.mode,
        )
        trace.warnings.extend(warnings)
        _write_result(result_path, {"ok": True, "trace": trace.model_dump(mode="json")})
        return 0
    except ParseFailure as exc:
        _write_result(
            result_path,
            {"ok": False, "error": {"code": exc.code, "message": exc.message}},
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        message = str(exc).strip() or exc.__class__.__name__
        _write_result(
            result_path,
            {
                "ok": False,
                "error": {
                    "code": "TRACE_FAILED",
                    "message": f"前向执行无法完成：{message[:500]}",
                },
            },
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
