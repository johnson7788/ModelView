from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import onnx

from backend.core.errors import ParseFailure
from backend.parsers.onnx_parser import OnnxGraphParser


def _write_result(result_path: Path, payload: dict) -> None:
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated ONNX → Model IR worker")
    parser.add_argument("model_path")
    parser.add_argument("result_path")
    parser.add_argument("model_id")
    parser.add_argument("name")
    parser.add_argument("version")
    parser.add_argument("max_nodes", type=int)
    args = parser.parse_args()
    result_path = Path(args.result_path)
    try:
        model = onnx.load_model_from_string(Path(args.model_path).read_bytes())
        onnx.checker.check_model(model, full_check=False)
        ir = OnnxGraphParser(
            model,
            model_id=args.model_id,
            name=args.name,
            version=args.version,
            max_nodes=args.max_nodes,
        ).build()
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
                    "code": "INVALID_ONNX_MODEL",
                    "message": f"无法解析该 ONNX 模型：{message[:500]}",
                },
            },
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
