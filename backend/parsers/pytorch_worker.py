from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import torch
from torch import nn

from backend.core.errors import ParseFailure
from backend.parsers.pytorch_parser import PyTorchGraphParser


def _write_result(result_path: Path, payload: dict) -> None:
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def _load_config(path: Path | None) -> Any:
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParseFailure("PYTORCH_CONFIG_INVALID", f"无法读取 JSON 配置：{exc}") from exc


def _signature_takes_positional(function: Any) -> tuple[bool, bool]:
    try:
        parameters = list(inspect.signature(function).parameters.values())
    except (TypeError, ValueError):
        return False, True
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_required = any(parameter.default is inspect.Parameter.empty for parameter in positional)
    return bool(positional), not has_required


def _call_factory(function: Any, config: Any, entrypoint: str) -> nn.Module:
    has_positional, can_call_without_args = _signature_takes_positional(function)
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        parameters = {}
    try:
        if config is not None and "config" in parameters:
            return function(config=config)
        if can_call_without_args:
            return function()
        if config is not None and has_positional:
            return function(config)
        raise ParseFailure(
            "MODEL_ENTRYPOINT_SIGNATURE",
            f"入口 {entrypoint} 需要参数，但模型没有提供配置或无法绑定参数。",
        )
    except ParseFailure:
        raise
    except Exception as exc:
        raise ParseFailure(
            "MODEL_INSTANTIATION_FAILED",
            f"入口 {entrypoint} 无法创建模型：{str(exc)[:400]}",
        ) from exc


def _instantiate(module: Any, config: Any) -> tuple[nn.Module, str]:
    for name in ("build_model", "get_model", "create_model", "make_model"):
        function = getattr(module, name, None)
        if callable(function):
            model = _call_factory(function, config, name)
            return _ensure_module(model, name), name

    candidates = [
        value
        for value in vars(module).values()
        if inspect.isclass(value)
        and issubclass(value, nn.Module)
        and value.__module__ == module.__name__
    ]
    if len(candidates) == 1:
        cls = candidates[0]
        model = _call_factory(cls, config, cls.__name__)
        return _ensure_module(model, cls.__name__), cls.__name__
    if len(candidates) > 1:
        names = ", ".join(cls.__name__ for cls in candidates[:6])
        raise ParseFailure(
            "MODEL_ENTRYPOINT_AMBIGUOUS",
            f"找到多个 nn.Module 子类（{names}）。请定义 build_model(config=None) 入口。",
        )
    raise ParseFailure(
        "MODEL_ENTRYPOINT_MISSING",
        "未找到 build_model / get_model 入口，或唯一的 nn.Module 子类。",
    )


def _ensure_module(model: Any, entrypoint: str) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise ParseFailure(
            "MODEL_ENTRYPOINT_INVALID",
            f"入口 {entrypoint} 没有返回 torch.nn.Module。",
        )
    return model


def _example_inputs(module: Any, config: Any, warnings: list[dict[str, str]]) -> tuple[Any, ...] | None:
    for name in ("example_inputs", "make_example_inputs", "sample_inputs"):
        function = getattr(module, name, None)
        if not callable(function):
            continue
        try:
            has_positional, can_call_without_args = _signature_takes_positional(function)
            if config is not None and has_positional:
                value = function(config)
            elif can_call_without_args:
                value = function()
            else:
                value = function(config) if config is not None else function()
        except Exception as exc:
            warnings.append(
                {
                    "code": "EXAMPLE_INPUTS_FAILED",
                    "message": f"example_inputs() 调用失败，维度保持未知：{str(exc)[:260]}",
                }
            )
            return None
        if isinstance(value, torch.Tensor):
            return (value,)
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            if all(isinstance(item, torch.Tensor) for item in value):
                return tuple(value)
            warnings.append(
                {
                    "code": "EXAMPLE_INPUTS_UNSUPPORTED",
                    "message": "example_inputs() 目前只支持由张量组成的 tuple/list，忽略示例输入。",
                }
            )
            return None
        warnings.append(
            {
                "code": "EXAMPLE_INPUTS_UNSUPPORTED",
                "message": "example_inputs() 返回了不支持的输入容器，忽略示例输入。",
            }
        )
        return None
    return None


def _read_weights(path: Path) -> dict[str, torch.Tensor]:
    try:
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ParseFailure(
            "PYTORCH_WEIGHTS_INVALID",
            "权重文件无法读取。.pt 仅支持 weights_only 安全的 state_dict，不能反序列化任意模型对象："
            f"{str(exc)[:300]}",
        ) from exc
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(
        isinstance(name, str) and isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise ParseFailure(
            "PYTORCH_WEIGHTS_INVALID",
            "权重内容不是 state_dict（字符串 → 张量）。请上传模型代码并配合 state_dict 权重。",
        )
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated PyTorch FX → Model IR worker")
    parser.add_argument("code_path")
    parser.add_argument("result_path")
    parser.add_argument("--code-filename", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config-path", default=None)
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--max-nodes", type=int, default=20_000)
    args = parser.parse_args()
    result_path = Path(args.result_path)

    try:
        torch.set_num_threads(1)
        code_path = Path(args.code_path).resolve()
        config = _load_config(Path(args.config_path) if args.config_path else None)
        sys.path.insert(0, str(code_path.parent))
        spec = importlib.util.spec_from_file_location("modelview_uploaded_model", code_path)
        if spec is None or spec.loader is None:
            raise ParseFailure("PYTORCH_CODE_INVALID", "无法加载 Python 模型代码。")
        module = importlib.util.module_from_spec(spec)
        sys.modules["modelview_uploaded_model"] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise ParseFailure(
                "PYTORCH_CODE_IMPORT_FAILED",
                f"导入模型代码失败：{str(exc)[:400]}",
            ) from exc
        model, entrypoint = _instantiate(module, config)
        warnings: list[dict[str, str]] = []
        weights_loaded = False
        if args.weights_path:
            weights_path = Path(args.weights_path)
            state = _read_weights(weights_path)
            try:
                result = model.load_state_dict(state, strict=False)
                missing = list(result.missing_keys)
                unexpected = list(result.unexpected_keys)
                if missing or unexpected:
                    warnings.append(
                        {
                            "code": "WEIGHTS_PARTIAL",
                            "message": (
                                f"权重与模型仅部分匹配：缺 {len(missing)} 项，多 {len(unexpected)} 项。"
                            ),
                        }
                    )
                weights_loaded = True
            except Exception as exc:
                warnings.append(
                    {
                        "code": "WEIGHTS_NOT_APPLIED",
                        "message": f"权重未应用到模型（架构可能不匹配）：{str(exc)[:260]}",
                    }
                )
        inputs = _example_inputs(module, config, warnings)
        ir = PyTorchGraphParser(
            model,
            model_id=args.model_id,
            name=args.name,
            version=args.version,
            code_filename=args.code_filename,
            code_path=code_path,
            example_inputs=inputs,
            max_nodes=args.max_nodes,
            extra_warnings=warnings,
        ).build()
        ir.metadata["entrypoint"] = entrypoint
        ir.metadata["weights_loaded"] = weights_loaded
        _write_result(result_path, {"ok": True, "ir": ir.model_dump(mode="json")})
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
                    "code": "PYTORCH_PARSE_FAILED",
                    "message": f"无法解析该 PyTorch 模型：{message[:500]}",
                },
            },
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
