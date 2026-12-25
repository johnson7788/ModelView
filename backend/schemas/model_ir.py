from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


DType = str
ShapeDim = int | str | None
TensorShape = list[ShapeDim] | None


class TensorSpec(BaseModel):
    """A tensor signature. A None shape means the rank is unknown."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: DType = "unknown"
    shape: TensorShape = None
    shape_source: Literal["declared", "inferred", "unknown"] = "unknown"
    role: Literal["activation", "input", "output", "parameter"] = "activation"


class NodeParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total: int = 0
    # ONNX does not express whether an initializer is frozen.
    trainable: int | None = None
    weight_names: list[str] = Field(default_factory=list)


class ModelNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    op_type: str
    category: str = "other"
    kind: Literal["op", "module", "io"]
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    inputs: list[TensorSpec] = Field(default_factory=list)
    outputs: list[TensorSpec] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    parameters: NodeParameters | None = None
    io_role: Literal["input", "output"] | None = None
    # Reserved extension points: source locations stay separate from layout hints.
    source: dict[str, Any] | None = None
    layout: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    tensor: str
    source_port: int = 0
    target_port: int = 0


class ParameterInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: str
    shape: list[int]
    count: int
    consumers: list[str] = Field(default_factory=list)


class ModelSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_count: int = 0
    module_count: int = 0
    edge_count: int = 0
    parameter_count: int = 0
    total_parameters: int = 0
    input_count: int = 0
    output_count: int = 0


class ModelIR(BaseModel):
    """Unified model intermediate representation shared by all renderers."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1"
    model_id: str
    name: str
    framework: Literal["onnx", "pytorch", "huggingface", "modelscope"] = "onnx"
    format: str = "onnx"
    version: str
    nodes: list[ModelNode]
    edges: list[ModelEdge]
    inputs: list[TensorSpec] = Field(default_factory=list)
    outputs: list[TensorSpec] = Field(default_factory=list)
    parameters: list[ParameterInfo] = Field(default_factory=list)
    summary: ModelSummary
    # Reserved for real forward execution records (V0.4); never mixed into static fields.
    execution: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
