from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "backend" / "data"


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if not raw:
        return default
    values = tuple(item.strip().rstrip("/") for item in raw.split(",") if item.strip())
    return values or default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = DEFAULT_DATA_DIR
    max_upload_bytes: int = 1024 ** 3
    parse_timeout_seconds: float = 360.0
    max_ir_nodes: int = 20_000
    allowed_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    allowed_origin_regex: str | None = r"http://(localhost|127\.0\.0\.1):\d+"
    log_level: str = "INFO"
    hub_timeout_seconds: float = 20.0
    hub_max_metadata_bytes: int = 32 * 1024 * 1024
    hub_hf_endpoints: tuple[str, ...] = ("https://huggingface.co", "https://hf-mirror.com")
    hub_modelscope_endpoint: str = "https://www.modelscope.cn"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    def model_dir(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def ensure_directories(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> "Settings":
        data_dir = Path(os.getenv("MODELVIEW_DATA_DIR", str(DEFAULT_DATA_DIR))).expanduser()
        return cls(
            data_dir=data_dir,
            max_upload_bytes=_env_int("MODELVIEW_MAX_UPLOAD_BYTES", 1024 ** 3),
            parse_timeout_seconds=float(os.getenv("MODELVIEW_PARSE_TIMEOUT_SECONDS", "360")),
            log_level=os.getenv("MODELVIEW_LOG_LEVEL", "INFO"),
            hub_timeout_seconds=float(os.getenv("MODELVIEW_HUB_TIMEOUT_SECONDS", "20")),
            hub_max_metadata_bytes=_env_int(
                "MODELVIEW_HUB_MAX_METADATA_BYTES", 32 * 1024 * 1024
            ),
            hub_hf_endpoints=_env_list(
                "MODELVIEW_HUB_HF_ENDPOINTS",
                ("https://huggingface.co", "https://hf-mirror.com"),
            ),
            hub_modelscope_endpoint=os.getenv(
                "MODELVIEW_HUB_MODELSCOPE_ENDPOINT", "https://www.modelscope.cn"
            ).rstrip("/"),
        )
