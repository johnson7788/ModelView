from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.model_ir import ModelSummary


ParseStatus = Literal["uploaded", "parsing", "parsed", "failed"]


class ParseError(BaseModel):
    code: str
    message: str


class ModelArtifact(BaseModel):
    role: Literal["model", "code", "config", "weights", "index"]
    filename: str
    size: int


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
    artifacts: list[ModelArtifact] = Field(default_factory=list)


class ArchitectureImportRequest(BaseModel):
    reference: str = Field(min_length=3, max_length=500)
    provider: Literal["auto", "huggingface", "modelscope"] = "auto"


class ModelListResponse(BaseModel):
    items: list[ModelRecord]
    total: int


class ExampleSummary(BaseModel):
    slug: str
    name: str
    version: str
    format: str
    description: str
    highlights: list[str] = Field(default_factory=list)
    summary: ModelSummary
    trace_supported: bool = False
    imported_model_id: str | None = None
    imported_parse_status: ParseStatus | None = None


class ExampleListResponse(BaseModel):
    items: list[ExampleSummary]
    total: int


class SourceFile(BaseModel):
    path: str
    language: str
    content: str


class ModelSourceResponse(BaseModel):
    files: list[SourceFile]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "modelview-studio"
    version: str = "0.1.0"
