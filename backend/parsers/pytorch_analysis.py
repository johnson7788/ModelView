from __future__ import annotations

from collections import Counter

from backend.schemas.model_ir import ModelIR
from backend.schemas.trace import FlopEstimate, FlopLayerEstimate, TraceEvent, TraceRun


def _out_numel(event: TraceEvent) -> int | None:
    return event.outputs[0].numel if event.outputs else None


def _in_features(event: TraceEvent) -> int | None:
    if not event.inputs or event.inputs[0].shape is None or not event.inputs[0].shape:
        return None
    return int(event.inputs[0].shape[-1])


def _weight_shape(model: ModelIR, event: TraceEvent) -> list[int] | None:
    if event.node_id is None:
        return None
    node = next((item for item in model.nodes if item.id == event.node_id), None)
    if node is None or node.parameters is None:
        return None
    by_name = {parameter.name: parameter for parameter in model.parameters}
    for name in node.parameters.weight_names:
        parameter = by_name.get(name)
        if parameter and len(parameter.shape) == 4:
            return parameter.shape
    return None


def _linear_like(event: TraceEvent) -> tuple[int, str] | None:
    in_features = _in_features(event)
    out_numel = _out_numel(event)
    if in_features is None or out_numel is None:
        return None
    return 2 * out_numel * in_features, "Linear: 2 × out_numel × in_features（bias 加未计）"


def _conv_like(event: TraceEvent, model: ModelIR) -> tuple[int, str] | None:
    out_numel = _out_numel(event)
    shape = _weight_shape(model, event)
    if out_numel is None or shape is None:
        return None
    _, in_channels, kernel_h, kernel_w = shape
    return (
        2 * out_numel * in_channels * kernel_h * kernel_w,
        "Conv2d: 2 × out_numel × in_channels × kernel_h × kernel_w（groups=1 假设）",
    )


def _elementwise(event: TraceEvent) -> tuple[int, str] | None:
    out_numel = _out_numel(event)
    if out_numel is None:
        return None
    return 4 * out_numel, "逐元素激活/规范化: ≈4 × out_numel 的保守估算"


def _normalization(event: TraceEvent) -> tuple[int, str] | None:
    out_numel = _out_numel(event)
    if out_numel is None:
        return None
    return 5 * out_numel, "Normalization: ≈5 × out_numel（均值/方差/缩放/偏置）"


def estimate_flops(trace: TraceRun, model: ModelIR) -> FlopEstimate | None:
    """Estimate MACs from real leaf-module events and real input shapes.

    Only leaf module calls are counted so container calls are not double
    counted. FX ``call_function`` / ``call_method`` operations (matmul,
    softmax, add, transpose, ...) are intentionally left uncovered and listed
    so the report stays an estimate rather than a fake benchmark.
    """

    if trace.status != "completed":
        return None
    layers: list[FlopLayerEstimate] = []
    unsupported: set[str] = set()
    known = {
        "linear",
        "lazylinear",
        "bilinear",
        "conv2d",
        "layernorm",
        "batchnorm1d",
        "batchnorm2d",
        "batchnorm3d",
        "groupnorm",
        "instancenorm1d",
        "instancenorm2d",
        "instancenorm3d",
        "rmsnorm",
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "tanh",
        "leakyrelu",
        "softmax",
        "logsoftmax",
        "dropout",
        "embedding",
        "identity",
    }
    for event in trace.events:
        if not event.is_leaf:
            continue
        lowered = event.module_class.lower()
        if lowered in {"embedding", "embeddingbag"}:
            flops = 0
            formula = "Embedding 查表：0 FLOPs"
        elif lowered in {"linear", "lazylinear", "bilinear"}:
            result = _linear_like(event)
            if result is None:
                unsupported.add(f"{event.module_path}: 缺少输入或输出 shape")
                continue
            flops, formula = result
        elif lowered == "conv2d":
            result = _conv_like(event, model)
            if result is None:
                unsupported.add(f"{event.module_path}: 缺少 4D 卷积权重或输出")
                continue
            flops, formula = result
        elif lowered in {"layernorm", "batchnorm1d", "batchnorm2d", "batchnorm3d", "groupnorm", "instancenorm1d", "instancenorm2d", "instancenorm3d", "rmsnorm"}:
            result = _normalization(event)
            if result is None:
                unsupported.add(f"{event.module_path}: 缺少输出 shape")
                continue
            flops, formula = result
        elif lowered in {"relu", "gelu", "silu", "sigmoid", "tanh", "leakyrelu", "softmax", "logsoftmax"}:
            result = _elementwise(event)
            if result is None:
                unsupported.add(f"{event.module_path}: 缺少输出 shape")
                continue
            flops, formula = result
        elif lowered in {"dropout", "identity"}:
            flops, formula = 0, f"{event.module_class}：推理态透传，0 FLOPs"
        elif lowered in known:
            flops, formula = 0, f"{event.module_class}：未给出单独口径"
        else:
            unsupported.add(f"{event.module_class} ({event.module_path})")
            continue
        layers.append(
            FlopLayerEstimate(
                event_id=event.event_id,
                node_id=event.node_id,
                module_path=event.module_path,
                module_class=event.module_class,
                call_index=event.call_index,
                flops=int(flops),
                formula=formula,
            )
        )

    fx_counts = Counter(
        node.op_type
        for node in model.nodes
        if node.kind == "op" and node.metadata.get("fx_op") in {"call_function", "call_method"}
    )
    uncovered = [f"{name} ×{count}" for name, count in sorted(fx_counts.items())]
    uncovered_containers = sorted(
        {
            f"{event.module_path} ({event.module_class})"
            for event in trace.events
            if not event.is_leaf and "attention" in event.module_class.lower()
        }
    )
    total = sum(layer.flops for layer in layers)
    return FlopEstimate(
        method="module_hooks_v1",
        input_source="example_inputs",
        input_shapes=[tensor.shape for tensor in trace.inputs],
        estimated_flops=int(total),
        estimated_macs=int(total // 2),
        covered_events=len(layers),
        uncovered_fx_ops=uncovered,
        uncovered_containers=uncovered_containers,
        unsupported_leaves=sorted(unsupported),
        notes=(
            "仅计 leaf 模块调用：Linear/Conv2d 用真实 in/out shape；Normalization 与逐元素激活为近似；"
            "bias 加法、FX 函数算子（matmul/softmax/add/transpose 等）与容器融合实现未计入。"
            "输入尺寸来自本次 example_inputs 的 Trace，不代表所有 batch/序列长度的性能。"
        ),
        layers=layers,
    )
