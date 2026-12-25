from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from backend.schemas.model_ir import ModelSummary


@dataclass(frozen=True)
class ExampleSpec:
    slug: str
    folder: str
    name: str
    version: str
    format: str
    original_filename: str
    description: str
    highlights: tuple[str, ...]
    summary: ModelSummary

    @property
    def model_id(self) -> str:
        return f"example-{self.slug}"

    @property
    def trace_supported(self) -> bool:
        return self.format == "pytorch"


def _summary(
    *,
    nodes: int,
    modules: int,
    edges: int,
    parameter_tensors: int,
    parameters: int,
    inputs: int,
    outputs: int,
) -> ModelSummary:
    return ModelSummary(
        node_count=nodes,
        module_count=modules,
        edge_count=edges,
        parameter_count=parameter_tensors,
        total_parameters=parameters,
        input_count=inputs,
        output_count=outputs,
    )


EXAMPLE_SPECS: tuple[ExampleSpec, ...] = (
    ExampleSpec(
        slug="transformer-demo",
        folder="transformer",
        name="Transformer Demo",
        version="v1",
        format="onnx",
        original_filename="transformer_demo.onnx",
        description="端到端 ONNX Transformer：真实计算图中的 Encoder、Attention、FFN 与残差连接。",
        highlights=("Encoder ×2", "Attention ×2", "45 条边"),
        summary=_summary(
            nodes=36,
            modules=6,
            edges=45,
            parameter_tensors=28,
            parameters=40514,
            inputs=1,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="tinytext-v1",
        folder="pytorch_demo",
        name="TinyTextModel Demo",
        version="v1",
        format="pytorch",
        original_filename="model.py",
        description="最小 PyTorch 文本模型。带模块源码映射、真实 Forward Hooks 与完整计算分析。",
        highlights=("源码联动", "真实 Trace", "3,312 参数"),
        summary=_summary(
            nodes=19,
            modules=3,
            edges=24,
            parameter_tensors=21,
            parameters=3312,
            inputs=1,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="attention-demo",
        folder="attention_demo",
        name="TinyAttention Demo",
        version="v1",
        format="pytorch",
        original_filename="model.py",
        description="4 头 MultiheadAttention，按层、按头切换真正的 8×8 attention 权重热力图。",
        highlights=("4 个 Attention 头", "真实权重"),
        summary=_summary(
            nodes=12,
            modules=3,
            edges=17,
            parameter_tensors=15,
            parameters=3280,
            inputs=1,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="moe-demo",
        folder="moe_demo",
        name="TinyMoE Demo",
        version="v1",
        format="pytorch",
        original_filename="model.py",
        description="Top-2 Sparse MoE：Router 与 4 个 Expert 组成多分支结构，真实 topk / where 事件可查。",
        highlights=("Top-2 路由", "4 个 Expert"),
        summary=_summary(
            nodes=47,
            modules=7,
            edges=66,
            parameter_tensors=20,
            parameters=5408,
            inputs=1,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="multimodal-demo",
        folder="multimodal_demo",
        name="TinyMultimodal Demo",
        version="v1",
        format="pytorch",
        original_filename="model.py",
        description="图像与文本双输入：VisionEncoder → TextEncoder → CrossModalAttentionFusion。",
        highlights=("双输入", "跨模态 Attention"),
        summary=_summary(
            nodes=24,
            modules=3,
            edges=28,
            parameter_tensors=25,
            parameters=3444,
            inputs=2,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="tinytext-v2",
        folder="compare_demo_v2",
        name="TinyTextModel Demo",
        version="v2",
        format="pytorch",
        original_filename="model.py",
        description="v1 的已知改动版：hidden 32→48、GELU、post_norm、head 改名 classifier，可直接做版本对比。",
        highlights=("对比示例 v2", "与 v1 同名", "3,864 参数"),
        summary=_summary(
            nodes=19,
            modules=3,
            edges=24,
            parameter_tensors=21,
            parameters=3864,
            inputs=1,
            outputs=1,
        ),
    ),
    ExampleSpec(
        slug="jepa-demo",
        folder="jepa_demo",
        name="TinyJEPA World Model",
        version="v1",
        format="pytorch",
        original_filename="model.py",
        description="动作条件的 JEPA 世界模型：上下文编码器、冻结 EMA 目标编码器与潜空间预测器。",
        highlights=("EMA 目标编码器", "潜空间预测", "3 输入 · 2 输出"),
        summary=_summary(
            nodes=22,
            modules=4,
            edges=26,
            parameter_tensors=25,
            parameters=3776,
            inputs=3,
            outputs=2,
        ),
    ),
)

EXAMPLE_BY_SLUG = {spec.slug: spec for spec in EXAMPLE_SPECS}


def examples_root() -> Path:
    return Path(__file__).resolve().parents[1] / "examples"
