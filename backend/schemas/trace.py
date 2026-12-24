from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TraceTensor(BaseModel):
    """A shape/dtype observation; the tensor payload itself is never serialized."""

    model_config = ConfigDict(extra="forbid")

    tensor_ref: str
    name: str | None = None
    dtype: str
    shape: list[int] | None = None
    numel: int | None = None
    requires_grad: bool | None = None


class TraceEvent(BaseModel):
    """One real forward-hook invocation of a PyTorch module."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    sequence: int
    node_id: str | None = None
    module_path: str
    module_class: str
    call_index: int
    call_key: str
    parent_event_id: str | None = None
    inputs: list[TraceTensor] = Field(default_factory=list)
    outputs: list[TraceTensor] = Field(default_factory=list)
    start_ms: float
    duration_ms: float | None = None
    is_leaf: bool = True


class TraceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    id: str
    model_id: str
    model_name: str
    model_version: str
    format: str = "pytorch"
    mode: Literal["inference"] = "inference"
    input_source: Literal["example_inputs"] = "example_inputs"
    status: Literal["completed", "failed"] = "completed"
    created_at: str
    duration_ms: float
    event_count: int
    error: str | None = None


class TraceRun(TraceSummary):
    inputs: list[TraceTensor] = Field(default_factory=list)
    outputs: list[TraceTensor] = Field(default_factory=list)
    events: list[TraceEvent] = Field(default_factory=list)
    warnings: list[dict[str, str]] = Field(default_factory=list)


class TraceListResponse(BaseModel):
    items: list[TraceSummary]
    total: int


class TraceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["inference"] = "inference"
