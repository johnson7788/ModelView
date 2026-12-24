from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import onnx
from onnx import AttributeProto, TensorProto

from backend.core.errors import ParseFailure
from backend.schemas.model_ir import (
    ModelEdge,
    ModelIR,
    ModelNode,
    ModelSummary,
    NodeParameters,
    ParameterInfo,
    TensorSpec,
)


LINEAR_OPS = {"matmul", "gemm", "conv", "convtranspose", "einsum"}
ACTIVATION_OPS = {
    "relu",
    "gelu",
    "sigmoid",
    "tanh",
    "erf",
    "leakyrelu",
    "elu",
    "selu",
    "silu",
    "swish",
    "hardswish",
    "hardsigmoid",
}
NORMALIZATION_OPS = {
    "layernormalization",
    "batchnormalization",
    "instancenormalization",
    "groupnormalization",
    "rmsnormalization",
    "lrn",
}
SHAPE_OPS = {
    "reshape",
    "transpose",
    "squeeze",
    "unsqueeze",
    "flatten",
    "expand",
    "tile",
    "concat",
    "split",
    "slice",
    "pad",
    "shape",
    "size",
    "gathernd",
}
ELEMENTWISE_OPS = {
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "neg",
    "clip",
    "abs",
    "sqrt",
    "exp",
    "log",
    "cast",
    "where",
    "equal",
    "greater",
    "less",
    "min",
    "max",
    "mean",
    "reciprocal",
}
REDUCTION_OPS = {
    "reducesum",
    "reducemean",
    "reducemax",
    "reducel2",
    "argmax",
    "argmin",
    "topk",
    "cumsum",
}


def _dtype_name(elem_type: int) -> str:
    if not elem_type:
        return "unknown"
    try:
        return onnx.helper.tensor_dtype_to_np_dtype(elem_type).name
    except Exception:
        try:
            return TensorProto.DataType.Name(elem_type).lower()
        except Exception:
            return "unknown"


def _type_info(type_proto: Any) -> tuple[list[int | str | None] | None, str]:
    if type_proto.WhichOneof("value") != "tensor_type":
        return None, "unknown"
    tensor_type = type_proto.tensor_type
    dtype = _dtype_name(tensor_type.elem_type)
    if not tensor_type.HasField("shape"):
        return None, dtype
    shape: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        kind = dim.WhichOneof("value")
        if kind == "dim_value":
            shape.append(int(dim.dim_value))
        elif kind == "dim_param":
            shape.append(dim.dim_param or None)
        else:
            shape.append(None)
    return shape, dtype


def _short_text(value: str, limit: int = 500) -> str:
    return value if len(value) <= limit else value[: limit - 1] + "…"


def _serialize_attribute(attribute: Any) -> Any:
    kind = attribute.type
    try:
        if kind == AttributeProto.FLOAT:
            return float(attribute.f)
        if kind == AttributeProto.INT:
            return int(attribute.i)
        if kind == AttributeProto.STRING:
            return _short_text(attribute.s.decode("utf-8", errors="replace"))
        if kind == AttributeProto.FLOATS:
            return [float(value) for value in attribute.floats]
        if kind == AttributeProto.INTS:
            return [int(value) for value in attribute.ints]
        if kind == AttributeProto.STRINGS:
            return [
                _short_text(value.decode("utf-8", errors="replace"))
                for value in attribute.strings
            ]
        if kind == AttributeProto.TENSOR:
            tensor = attribute.t
            return {
                "tensor": {
                    "dims": [int(dim) for dim in tensor.dims],
                    "dtype": _dtype_name(tensor.data_type),
                    "data": "<omitted>",
                }
            }
        if kind == AttributeProto.SPARSE_TENSOR:
            sparse = attribute.sparse_tensor
            return {
                "sparse_tensor": {
                    "dims": [int(dim) for dim in sparse.dims],
                    "dtype": _dtype_name(sparse.values.data_type),
                }
            }
        if kind == AttributeProto.GRAPH:
            graph = attribute.g
            return {
                "graph": {
                    "name": graph.name,
                    "node_count": len(graph.node),
                    "input_count": len(graph.input),
                    "output_count": len(graph.output),
                    "note": "子图未在 V0.1 中展开",
                }
            }
        if kind == AttributeProto.GRAPHS:
            return {
                "graphs": [
                    {
                        "name": graph.name,
                        "node_count": len(graph.node),
                        "note": "子图未在 V0.1 中展开",
                    }
                    for graph in attribute.graphs[:20]
                ]
            }
        if kind == AttributeProto.TYPE_PROTO:
            shape, dtype = _type_info(attribute.tp)
            return {"type": {"shape": shape, "dtype": dtype}}
    except Exception:
        pass
    try:
        return {"type": AttributeProto.AttributeType.Name(kind)}
    except Exception:
        return {"type": str(kind)}


def classify_op(op_type: str) -> str:
    name = op_type.lower()
    if name in LINEAR_OPS:
        return "linear"
    if name in ACTIVATION_OPS or name in {"softmax", "logsoftmax"}:
        return "activation"
    if name in NORMALIZATION_OPS:
        return "normalization"
    if name in {"gather", "gatherelements", "embedding"}:
        return "embedding"
    if name in SHAPE_OPS:
        return "shape"
    if name in ELEMENTWISE_OPS:
        return "elementwise"
    if name in REDUCTION_OPS:
        return "reduction"
    if name in {"if", "loop", "scan"}:
        return "control"
    if name in {
        "attention",
        "multiheadattention",
        "qlinearattention",
        "packedmultiheadattention",
    }:
        return "attention"
    if name in {"constant", "constantofshape", "randomnormal", "randomuniform"}:
        return "constant"
    return "other"


class OnnxGraphParser:
    """Convert an ONNX graph into the framework-neutral Model IR.

    The parser uses only declared/inferred metadata; it never executes the model.
    Attention and FFN modules are inferred from simple, verifiable subgraph
    patterns. A fused op without visible internal nodes stays one op.
    """

    def __init__(
        self,
        model: onnx.ModelProto,
        *,
        model_id: str,
        name: str,
        version: str,
        max_nodes: int = 20_000,
    ):
        self.model = model
        self.original_graph = model.graph
        self.model_id = model_id
        self.name = name
        self.version = version
        self.max_nodes = max_nodes
        self.warnings: list[dict[str, str]] = []
        self.graph = self._prepare_graph()
        self.tensors: dict[str, TensorSpec] = {}
        self.initializers: set[str] = set()
        self.parameter_counts: dict[str, int] = {}
        self.parameter_info: dict[str, ParameterInfo] = {}
        self.nodes_by_id: dict[str, ModelNode] = {}
        self.edges: list[ModelEdge] = []
        self.producer_by_tensor: dict[str, tuple[str, int]] = {}
        self.consumers_by_tensor: dict[str, list[str]] = defaultdict(list)
        self.op_nodes: list[ModelNode] = []
        self.io_nodes: list[ModelNode] = []
        self.modules: list[ModelNode] = []
        self._op_index = 0

    def _prepare_graph(self) -> onnx.GraphProto:
        graph = self.original_graph
        if len(graph.node) > self.max_nodes:
            raise ParseFailure(
                "MODEL_TOO_LARGE",
                f"模型包含 {len(graph.node)} 个节点，超过 V0.1 的 {self.max_nodes} 节点上限。",
            )
        self._declared_tensors = self._collect_tensors(
            graph.input, graph.output, graph.value_info, source="declared"
        )
        self._inferred_tensors: dict[str, TensorSpec] = {}
        try:
            inferred = onnx.shape_inference.infer_shapes(
                self.model, strict_mode=False, data_prop=False
            )
            self._inferred_tensors = self._collect_tensors(
                inferred.graph.value_info, source="inferred"
            )
        except Exception as exc:
            self._warn(
                "SHAPE_INFERENCE_SKIPPED",
                f"ONNX 静态形状推断未完成，仅使用文件中声明的形状：{_short_text(str(exc), 180)}",
            )
        return graph

    @staticmethod
    def _collect_tensors(*groups: Any, source: str) -> dict[str, TensorSpec]:
        result: dict[str, TensorSpec] = {}
        for group in groups:
            for value in group:
                shape, dtype = _type_info(value.type)
                if shape is None and dtype == "unknown":
                    continue
                result[value.name] = TensorSpec(
                    name=value.name,
                    dtype=dtype,
                    shape=shape,
                    shape_source=source if shape is not None else "unknown",
                )
        return result

    def _warn(self, code: str, message: str, node_id: str | None = None) -> None:
        if len(self.warnings) >= 100:
            return
        warning = {"code": code, "message": message}
        if node_id:
            warning["node_id"] = node_id
        self.warnings.append(warning)

    def _tensor(self, name: str, *, role: str = "activation") -> TensorSpec:
        if name in self.tensors:
            return self.tensors[name].model_copy(update={"role": role})
        if name in self._declared_tensors:
            return self._declared_tensors[name].model_copy(update={"role": role})
        if name in self._inferred_tensors:
            return self._inferred_tensors[name].model_copy(update={"role": role})
        return TensorSpec(name=name, role=role)

    def _collect_initializers(self) -> None:
        for value in self.graph.initializer:
            name = value.name
            self.initializers.add(name)
            shape = [int(dim) for dim in value.dims]
            dtype = _dtype_name(value.data_type)
            count = math.prod(shape) if shape else 1
            self.parameter_counts[name] = count
            self.parameter_info[name] = ParameterInfo(
                name=name, dtype=dtype, shape=shape, count=count, consumers=[]
            )
            self.tensors[name] = TensorSpec(
                name=name, dtype=dtype, shape=shape, shape_source="declared", role="parameter"
            )
        if self.graph.sparse_initializer:
            self._warn(
                "SPARSE_INITIALIZER_UNSUPPORTED",
                f"模型包含 {len(self.graph.sparse_initializer)} 个稀疏权重，暂未计入参数统计。",
            )

    def _build_io_nodes(self) -> None:
        input_index = 0
        for value in self.graph.input:
            if value.name in self.initializers:
                continue
            tensor = self._tensor(value.name, role="input")
            node_id = f"io:input:{input_index}"
            node = ModelNode(
                id=node_id,
                name=value.name,
                op_type="Input",
                category="input",
                kind="io",
                io_role="input",
                outputs=[tensor],
            )
            self.io_nodes.append(node)
            self.nodes_by_id[node_id] = node
            self.producer_by_tensor[value.name] = (node_id, 0)
            input_index += 1
        for value in self.graph.output:
            tensor = self._tensor(value.name, role="output")
            node_id = f"io:output:{len(self.io_nodes)}"
            node = ModelNode(
                id=node_id,
                name=value.name,
                op_type="Output",
                category="output",
                kind="io",
                io_role="output",
                inputs=[tensor],
            )
            self.io_nodes.append(node)
            self.nodes_by_id[node_id] = node
        self.graph_input_names = {
            value.name for value in self.graph.input if value.name not in self.initializers
        }

    def _build_op_nodes(self) -> None:
        for index, onnx_node in enumerate(self.graph.node):
            node_id = f"op:{index}"
            op_type = onnx_node.op_type
            attrs: dict[str, Any] = {}
            has_subgraph = False
            for attribute in onnx_node.attribute:
                attrs[attribute.name] = _serialize_attribute(attribute)
                if attribute.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS):
                    has_subgraph = True
            if has_subgraph:
                self._warn(
                    "CONTROL_FLOW_NOT_EXPANDED",
                    f"算子 {op_type} 包含子图（控制流），V0.1 仅显示外层节点。",
                    node_id,
                )

            inputs: list[TensorSpec] = []
            weight_names: list[str] = []
            for name in onnx_node.input:
                if not name:
                    continue
                if name in self.initializers:
                    inputs.append(self._tensor(name, role="parameter"))
                    weight_names.append(name)
                else:
                    inputs.append(self._tensor(name))
            outputs = [self._tensor(name) for name in onnx_node.output]

            parameters = None
            if weight_names:
                unique_weights = list(dict.fromkeys(weight_names))
                parameters = NodeParameters(
                    total=sum(self.parameter_counts[name] for name in unique_weights),
                    trainable=None,
                    weight_names=unique_weights,
                )
                for name in unique_weights:
                    consumers = self.parameter_info[name].consumers
                    if node_id not in consumers:
                        consumers.append(node_id)

            node = ModelNode(
                id=node_id,
                name=onnx_node.name or f"{op_type} #{index + 1}",
                op_type=op_type,
                category=classify_op(op_type),
                kind="op",
                inputs=inputs,
                outputs=outputs,
                attributes=attrs,
                parameters=parameters,
                metadata={"onnx_index": index},
            )
            self.op_nodes.append(node)
            self.nodes_by_id[node_id] = node
            self._op_index += 1
            for port, output in enumerate(outputs):
                if output.name in self.producer_by_tensor:
                    self._warn(
                        "DUPLICATE_TENSOR_PRODUCER",
                        f"张量 {output.name} 有多个产生者，连接关系按首次出现解析。",
                        node_id,
                    )
                    continue
                self.producer_by_tensor[output.name] = (node_id, port)

    def _build_edges(self) -> None:
        for node in self.op_nodes:
            for port, tensor in enumerate(node.inputs):
                if tensor.role == "parameter":
                    continue
                producer = self.producer_by_tensor.get(tensor.name)
                if producer is None:
                    self._warn(
                        "UNRESOLVED_TENSOR",
                        f"节点 {node.name} 的输入 {tensor.name} 没有产生者。",
                        node.id,
                    )
                    continue
                self.consumers_by_tensor[tensor.name].append(node.id)
                self._add_edge(producer[0], node.id, tensor.name, producer[1], port)
        for node in self.io_nodes:
            if node.io_role != "output":
                continue
            tensor = node.inputs[0]
            producer = self.producer_by_tensor.get(tensor.name)
            if producer is None:
                self._warn(
                    "UNRESOLVED_OUTPUT",
                    f"模型输出 {tensor.name} 没有产生者。",
                    node.id,
                )
                continue
            self._add_edge(producer[0], node.id, tensor.name, producer[1], 0)

    def _add_edge(
        self,
        source: str,
        target: str,
        tensor: str,
        source_port: int,
        target_port: int,
    ) -> None:
        self.edges.append(
            ModelEdge(
                id=f"edge:{len(self.edges)}",
                source=source,
                target=target,
                tensor=tensor,
                source_port=source_port,
                target_port=target_port,
            )
        )

    @staticmethod
    def _activation_inputs(node: ModelNode) -> list[TensorSpec]:
        return [tensor for tensor in node.inputs if tensor.role != "parameter"]

    def _create_module(
        self,
        kind: str,
        index: int,
        members: list[str],
        evidence: str,
    ) -> ModelNode:
        member_nodes = [self.nodes_by_id[member_id] for member_id in members]
        member_outputs = {
            output.name for member in member_nodes for output in member.outputs
        }
        module_inputs: list[TensorSpec] = []
        seen_inputs: set[str] = set()
        for member in member_nodes:
            for tensor in member.inputs:
                if tensor.role == "parameter" or tensor.name in member_outputs:
                    continue
                if tensor.name in seen_inputs:
                    continue
                seen_inputs.add(tensor.name)
                module_inputs.append(tensor.model_copy(update={"role": "activation"}))

        consumed_inside = {
            tensor.name
            for member in member_nodes
            for tensor in member.inputs
            if tensor.role != "parameter"
        }
        module_outputs: list[TensorSpec] = []
        seen_outputs: set[str] = set()
        for member in member_nodes:
            for tensor in member.outputs:
                if tensor.name in consumed_inside or tensor.name in seen_outputs:
                    continue
                seen_outputs.add(tensor.name)
                module_outputs.append(tensor)

        weight_names: list[str] = []
        for member in member_nodes:
            if member.parameters:
                for weight_name in member.parameters.weight_names:
                    if weight_name not in weight_names:
                        weight_names.append(weight_name)
        parameters = (
            NodeParameters(
                total=sum(self.parameter_counts[name] for name in weight_names),
                trainable=None,
                weight_names=weight_names,
            )
            if weight_names
            else None
        )
        if kind == "attention":
            display = "Attention" if index == 1 else f"Attention {index}"
            op_type = "Attention"
            category = "attention"
        elif kind == "ffn":
            display = "FFN" if index == 1 else f"FFN {index}"
            op_type = "FFN"
            category = "ffn"
        else:
            display = "Transformer block" if index == 1 else f"Transformer block {index}"
            op_type = "TransformerBlock"
            category = "block"
        module_id = f"module:{kind}:{index}"
        module = ModelNode(
            id=module_id,
            name=display,
            op_type=op_type,
            category=category,
            kind="module",
            parent_id=None,
            children=list(members),
            inputs=module_inputs,
            outputs=module_outputs,
            parameters=parameters,
            metadata={
                "inferred": True,
                "evidence": evidence,
                "pattern": "attention-core" if kind == "attention" else "linear-activation-linear",
            },
        )
        for member in member_nodes:
            member.parent_id = module_id
        self.modules.append(module)
        self.nodes_by_id[module_id] = module
        return module

    def _infer_modules(self) -> None:
        by_id = self.nodes_by_id
        op_order = {node.id: index for index, node in enumerate(self.op_nodes)}
        assigned: set[str] = set()
        attention_index = 0
        ffn_index = 0

        for softmax in self.op_nodes:
            if softmax.id in assigned or softmax.op_type.lower() != "softmax":
                continue
            chain: list[str] = [softmax.id]
            softmax_inputs = self._activation_inputs(softmax)
            if not softmax_inputs:
                continue
            producer = self.producer_by_tensor.get(softmax_inputs[0].name)
            found_qk: ModelNode | None = None
            while producer:
                candidate = by_id.get(producer[0])
                if candidate is None or candidate.kind != "op":
                    break
                op = candidate.op_type.lower()
                inputs = self._activation_inputs(candidate)
                if op in {"mul", "div", "cast"} and len(inputs) == 1 and candidate.id not in assigned:
                    chain.append(candidate.id)
                    producer = self.producer_by_tensor.get(inputs[0].name)
                    continue
                if op in {"matmul", "gemm"} and len(inputs) >= 2 and candidate.id not in assigned:
                    chain.append(candidate.id)
                    found_qk = candidate
                break
            if found_qk is None:
                continue
            if not softmax.outputs:
                continue
            av: ModelNode | None = None
            for consumer_id in self.consumers_by_tensor.get(softmax.outputs[0].name, []):
                consumer = by_id.get(consumer_id)
                if (
                    consumer is not None
                    and consumer.id not in assigned
                    and consumer.op_type.lower() in {"matmul", "gemm"}
                    and len(self._activation_inputs(consumer)) >= 2
                ):
                    av = consumer
                    break
            if av is None:
                continue
            members = sorted(set(chain + [av.id]), key=lambda item: op_order[item])
            attention_index += 1
            self._create_module(
                "attention",
                attention_index,
                members,
                "QK MatMul → Softmax → AV MatMul（结构推断）",
            )
            assigned.update(members)

        for activation in self.op_nodes:
            if activation.id in assigned or activation.op_type.lower() not in ACTIVATION_OPS:
                continue
            inputs = self._activation_inputs(activation)
            if not inputs:
                continue
            upstream_pair = self.producer_by_tensor.get(inputs[0].name)
            upstream = by_id.get(upstream_pair[0]) if upstream_pair else None
            if (
                upstream is None
                or upstream.id in assigned
                or upstream.op_type.lower() not in {"matmul", "gemm"}
                or len(self._activation_inputs(upstream)) != 1
            ):
                continue
            if not activation.outputs:
                continue
            downstream: ModelNode | None = None
            for consumer_id in self.consumers_by_tensor.get(activation.outputs[0].name, []):
                consumer = by_id.get(consumer_id)
                if (
                    consumer is not None
                    and consumer.id not in assigned
                    and consumer.op_type.lower() in {"matmul", "gemm"}
                    and len(self._activation_inputs(consumer)) == 1
                ):
                    downstream = consumer
                    break
            if downstream is None:
                continue
            members = sorted(
                [upstream.id, activation.id, downstream.id], key=lambda item: op_order[item]
            )
            ffn_index += 1
            self._create_module(
                "ffn",
                ffn_index,
                members,
                "Linear → Activation → Linear（结构推断）",
            )
            assigned.update(members)

    def _infer_transformer_blocks(self) -> None:
        """Group a recognizable Attention + FFN segment into a nested block.

        Boundaries come from structure, not layer names: a block starts at the
        normalization feeding an Attention core and ends after the matching FFN
        segment (including trailing residual/normalization operators). Without
        both an Attention and a following FFN the nodes are left untouched.
        """

        def order_of(node_id: str) -> int:
            node = self.nodes_by_id[node_id]
            if node.kind == "op":
                return int(node.metadata.get("onnx_index", 0))
            if not node.children:
                return 1_000_000
            return min(order_of(child_id) for child_id in node.children)

        top = sorted(
            (
                node
                for node in self.nodes_by_id.values()
                if node.kind != "io" and node.parent_id is None
            ),
            key=lambda node: order_of(node.id),
        )
        attention_positions = [
            index
            for index, node in enumerate(top)
            if node.kind == "module" and node.category == "attention"
        ]
        if not attention_positions:
            return

        starts: dict[int, int] = {}
        for attention_index, position in enumerate(attention_positions):
            previous_attention = (
                attention_positions[attention_index - 1] if attention_index > 0 else -1
            )
            for candidate in range(position - 1, previous_attention, -1):
                node = top[candidate]
                if node.kind == "op" and node.category == "normalization":
                    starts[position] = candidate
                    break

        claimed: set[int] = set()
        block_index = 0
        for attention_index, position in enumerate(attention_positions):
            start = starts.get(position)
            if start is None or start in claimed:
                continue
            next_attention = (
                attention_positions[attention_index + 1]
                if attention_index + 1 < len(attention_positions)
                else None
            )
            limit = next_attention if next_attention is not None else len(top)
            ffn_position = next(
                (
                    index
                    for index in range(position + 1, limit)
                    if top[index].kind == "module" and top[index].category == "ffn"
                ),
                None,
            )
            if ffn_position is None:
                continue

            if next_attention is not None and next_attention in starts:
                end = starts[next_attention] - 1
            elif next_attention is None:
                end = ffn_position
                cursor = ffn_position + 1
                while (
                    cursor < len(top)
                    and top[cursor].kind == "op"
                    and top[cursor].category in {"elementwise", "normalization"}
                ):
                    end = cursor
                    cursor += 1
            else:
                continue

            positions = list(range(start, end + 1))
            if not positions or any(index in claimed for index in positions):
                continue
            if not any(
                top[index].kind == "module" and top[index].category == "attention"
                for index in positions
            ) or not any(
                top[index].kind == "module" and top[index].category == "ffn"
                for index in positions
            ):
                continue
            block_index += 1
            self._create_module(
                "block",
                block_index,
                [top[index].id for index in positions],
                "Normalization → Attention → Residual → FFN → Residual（结构推断）",
            )
            claimed.update(positions)

    def _build_metadata(self) -> dict[str, Any]:
        opset = None
        for item in self.model.opset_import:
            if item.domain in ("", "ai.onnx"):
                opset = int(item.version)
                break
        return {
            "parser": "onnx-graph-parser/0.1",
            "ir_version": int(self.model.ir_version),
            "opset": opset,
            "producer": self.model.producer_name or None,
            "warnings": self.warnings,
            "module_inference": "structural-patterns",
        }

    def build(self) -> ModelIR:
        self._collect_initializers()
        self._build_io_nodes()
        self._build_op_nodes()
        self._build_edges()
        self._infer_modules()
        self._infer_transformer_blocks()

        all_nodes = [*self.io_nodes, *self.modules, *self.op_nodes]
        all_parameters = list(self.parameter_info.values())
        top_inputs = [
            self._tensor(name, role="input") for name in self.graph_input_names
        ]
        top_outputs = [
            self._tensor(value.name, role="output") for value in self.graph.output
        ]
        summary = ModelSummary(
            node_count=len(self.op_nodes),
            module_count=len(self.modules),
            edge_count=len(self.edges),
            parameter_count=len(all_parameters),
            total_parameters=sum(self.parameter_counts.values()),
            input_count=len(top_inputs),
            output_count=len(top_outputs),
        )
        return ModelIR(
            model_id=self.model_id,
            name=self.name,
            framework="onnx",
            format="onnx",
            version=self.version,
            nodes=all_nodes,
            edges=self.edges,
            inputs=top_inputs,
            outputs=top_outputs,
            parameters=all_parameters,
            summary=summary,
            metadata=self._build_metadata(),
        )
