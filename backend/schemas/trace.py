from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TraceTensorStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    abs_mean: float | None = None
    sample: list[float] = Field(default_factory=list)


class TraceTensor(BaseModel):
    """A shape/dtype observation; the tensor payload itself is never serialized."""

    model_config = ConfigDict(extra="forbid")

    tensor_ref: str
    name: str | None = None
    dtype: str
    shape: list[int] | None = None
    numel: int | None = None
    requires_grad: bool | None = None
    stats: TraceTensorStats | None = None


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


class TraceAttentionHead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    head_index: int
    values: list[list[float]]


class TraceAttention(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    node_id: str | None = None
    module_path: str
    module_class: str
    call_index: int
    num_heads: int
    query_length: int
    key_length: int
    sample_index: int = 0
    heads: list[TraceAttentionHead]


class TraceParameterSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int
    trainable: int
    frozen: int
    unique_tensors: int
    shared_aliases: int


class FlopLayerEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: str
    node_id: str | None = None
    module_path: str
    module_class: str
    call_index: int
    flops: int
    formula: str


class FlopEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str
    input_source: Literal["example_inputs"] = "example_inputs"
    input_shapes: list[list[int] | None] = Field(default_factory=list)
    estimated_flops: int
    estimated_macs: int
    covered_events: int
    uncovered_fx_ops: list[str] = Field(default_factory=list)
    uncovered_containers: list[str] = Field(default_factory=list)
    unsupported_leaves: list[str] = Field(default_factory=list)
    notes: str
    layers: list[FlopLayerEstimate] = Field(default_factory=list)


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
    attention: list[TraceAttention] = Field(default_factory=list)
    parameter_summary: TraceParameterSummary | None = None
    flops_estimate: FlopEstimate | None = None


class TraceListResponse(BaseModel):
    items: list[TraceSummary]
    total: int


class TraceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["inference"] = "inference"
