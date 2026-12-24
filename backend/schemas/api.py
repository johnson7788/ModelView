from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.model_ir import ModelSummary


ParseStatus = Literal["uploaded", "parsing", "parsed", "failed"]


class ParseError(BaseModel):
    code: str
    message: str


class ModelRecord(BaseModel):
    id: str
    name: str
    version: str
    format: str
    original_filename: str
    file_size: int
    sha256: str
    created_at: str
    updated_at: str
    parse_status: ParseStatus
    parse_error: ParseError | None = None
    summary: ModelSummary | None = None


class ModelListResponse(BaseModel):
    items: list[ModelRecord]
    total: int


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "modelview-studio"
    version: str = "0.1.0"
