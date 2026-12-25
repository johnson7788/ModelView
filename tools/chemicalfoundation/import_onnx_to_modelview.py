#!/usr/bin/env python3
"""Upload the converted ChemicalFoundation ONNX files to a running ModelView.

By default this targets http://127.0.0.1:8000 (the local ModelView backend).
Existing models are skipped by SHA-256 so the command is safe to repeat.

    .venv/bin/python tools/chemicalfoundation/import_onnx_to_modelview.py \
      --api http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "exports/chemicalfoundation/export_manifest.json"


def request_json(method: str, url: str, body: bytes | None = None, headers=None) -> dict:
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def multipart(fields: dict[str, str], file_path: Path):
    boundary = f"----modelview-onnx-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                f"{value}\r\n"
            ).encode()
        )
    chunks.append(
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{file_path.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        ).encode()
    )
    chunks.append(file_path.read_bytes())
    chunks.append(f"\r\n--{boundary}--\r\n".encode())
    return boundary, b"".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--family", action="append", help="optional family filter")
    args = parser.parse_args()
    api = args.api.rstrip("/")
    manifest = json.loads(args.manifest.read_text())
    records = manifest["models"]
    if args.family:
        records = [record for record in records if record["family"] in args.family]

    listing = request_json("GET", f"{api}/api/models")
    existing = {item.get("sha256") for item in listing.get("items", [])}
    uploaded = skipped = failed = 0
    for record in records:
        if record["onnx_sha256"] in existing:
            skipped += 1
            continue
        file_path = ROOT / record["onnx"]
        boundary, body = multipart(
            {"name": record["modelview_name"], "version": "v1"}, file_path
        )
        try:
            created = request_json(
                "POST",
                f"{api}/api/models",
                body,
                {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            model_id = created["id"]
            request_json("POST", f"{api}/api/models/{model_id}/parse")
            for _ in range(240):
                current = request_json("GET", f"{api}/api/models/{model_id}")
                if current.get("parse_status") == "parsed":
                    break
                if current.get("parse_status") == "failed":
                    raise RuntimeError(current.get("parse_error") or "parse failed")
                time.sleep(0.25)
            else:
                raise TimeoutError("parse did not finish")
            uploaded += 1
            existing.add(record["onnx_sha256"])
            print(f"OK {record['modelview_name']} → {model_id}")
        except Exception as exc:
            failed += 1
            print(f"FAILED {record['modelview_name']}: {exc}")
    print(
        f"uploaded={uploaded} skipped_existing={skipped} failed={failed} "
        f"total_in_manifest={len(records)}"
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
