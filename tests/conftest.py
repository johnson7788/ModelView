from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.core.config import Settings  # noqa: E402
from backend.main import create_app  # noqa: E402
from examples.transformer.generate_demo import build_demo_model  # noqa: E402


@pytest.fixture(scope="session")
def demo_model():
    return build_demo_model()


@pytest.fixture(scope="session")
def demo_onnx_bytes(demo_model):
    return demo_model.SerializeToString()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        parse_timeout_seconds=10,
        log_level="WARNING",
    )


@pytest.fixture
def app(settings: Settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
