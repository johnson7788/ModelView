from __future__ import annotations

import inspect
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn
from torch.fx import Node as FxNode
from torch.fx import Tracer
from torch.fx.passes.shape_prop import ShapeProp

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


LINEAR_MODULES = {
    "linear",
    "lazylinear",
    "bilinear",
    "conv1d",
    "conv2d",
    "conv3d",
    "convtranspose1d",
    "convtranspose2d",
    "convtranspose3d",
    "lstm",
    "gru",
    "rnn",
    "rnncell",
    "lstmcell",
    "grucell",
}
ACTIVATION_MODULES = {
    "relu",
    "relu6",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "leakyrelu",
    "elu",
    "selu",
    "softmax",
    "logsoftmax",
    "dropout",
    "dropout1d",
    "dropout2d",
    "dropout3d",
    "softplus",
    "hardswish",
    "hardsigmoid",
}
NORMALIZATION_MODULES = {
    "layernorm",
    "batchnorm1d",
    "batchnorm2d",
    "batchnorm3d",
    "groupnorm",
    "instancenorm1d",
    "instancenorm2d",
    "instancenorm3d",
    "rmsnorm",
    "localresponsenorm",
}
EMBEDDING_MODULES = {"embedding", "embeddingbag"}

LINEAR_FUNCTIONS = {"matmul", "bmm", "mm", "addmm", "einsum", "conv", "conv1d", "conv2d", "conv3d", "linear"}
ACTIVATION_FUNCTIONS = {
    "relu",
    "relu_",
    "gelu",
    "silu",
    "sigmoid",
    "tanh",
    "softmax",
    "log_softmax",
    "leaky_relu",
    "elu",
    "selu",
    "dropout",
}
NORMALIZATION_FUNCTIONS = {
    "layer_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "rms_norm",
}
ELEMENTWISE_FUNCTIONS = {
    "add",
    "sub",
    "mul",
    "truediv",
    "div",
    "floordiv",
    "pow",
    "neg",
    "abs",
    "sqrt",
    "exp",
    "log",
    "clamp",
    "where",
    "eq",
    "ne",
    "lt",
    "gt",
    "le",
    "ge",
    "maximum",
    "minimum",
}
SHAPE_FUNCTIONS = {
    "transpose",
    "permute",
    "reshape",
    "view",
    "flatten",
    "squeeze",
    "unsqueeze",
    "expand",
    "zeros_like",
    "ones_like",
    "empty_like",
    "full_like",
    "cat",
    "concat",
    "concatenate",
    "stack",
    "split",
    "chunk",
    "slice",
    "narrow",
    "getitem",
    "contiguous",
    "to",
    "type_as",
    "size",
    "dim",
    "numel",
}
REDUCTION_FUNCTIONS = {"sum", "mean", "max", "min", "amax", "amin", "argmax", "argmin", "topk", "cumsum"}


def _dtype_name(dtype: Any) -> str:
    text = str(dtype)
    return text.removeprefix("torch.") if text else "unknown"


def _shape_from_meta(meta: dict[str, Any]) -> tuple[list[int | str | None] | None, str, bool]:
    tensor_meta = meta.get("tensor_meta")
    if tensor_meta is None or not hasattr(tensor_meta, "shape"):
        return None, "unknown", False
    shape: list[int | str | None] = []
    for dim in tensor_meta.shape:
        try:
            shape.append(int(dim))
        except (TypeError, ValueError):
            shape.append(str(dim) if dim is not None else None)
    return shape, _dtype_name(getattr(tensor_meta, "dtype", "unknown")), True


def _spec_from_meta(name: str, meta: dict[str, Any], role: str = "activation") -> TensorSpec:
    shape, dtype, known = _shape_from_meta(meta)
    return TensorSpec(
        name=name,
        dtype=dtype,
        shape=shape,
        shape_source="inferred" if known else "unknown",
        role=role,
    )


def classify_pytorch_module(class_name: str, *, container: bool = False) -> str:
    name = class_name.lower()
    if "attention" in name:
        return "attention"
    if container and any(token in name for token in ("feedforward", "ffn", "mlp")):
        return "ffn"
    if container and any(token in name for token in ("encoder", "decoder", "block")):
        return "block"
    if name in LINEAR_MODULES:
        return "linear"
    if name in ACTIVATION_MODULES:
        return "activation"
    if name in NORMALIZATION_MODULES:
        return "normalization"
    if name in EMBEDDING_MODULES:
        return "embedding"
    if container:
        return "block" if "layer" in name else "ffn" if "net" in name else "other"
    return "other"


def classify_pytorch_function(name: str) -> str:
    lowered = name.lower().strip("< >")
    if lowered in LINEAR_FUNCTIONS:
        return "linear"
    if lowered in ACTIVATION_FUNCTIONS:
        return "activation"
    if lowered in NORMALIZATION_FUNCTIONS:
        return "normalization"
    if lowered in ELEMENTWISE_FUNCTIONS:
        return "elementwise"
    if lowered in SHAPE_FUNCTIONS:
        return "shape"
    if lowered in REDUCTION_FUNCTIONS:
        return "reduction"
    return "other"


def _target_name(target: Any, op: str) -> str:
    if op == "call_method":
        return str(target)
    name = getattr(target, "__name__", None)
    if name:
        return str(name)
    return str(target).rsplit(".", 1)[-1].strip("<>")


def _flatten_nodes(value: Any) -> Iterable[FxNode]:
    if isinstance(value, FxNode):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten_nodes(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _flatten_nodes(item)


class PyTorchGraphParser:
    """Build the shared Model IR from a real torch.nn.Module and its FX graph.

    The FX graph supplies dataflow and operator details. ``named_modules()``
    supplies the user-authored module hierarchy, and ``nn_module_stack`` on
    each FX node joins both views. If FX symbolic tracing fails (custom ops,
    data-dependent control flow, ...), the parser returns a module-tree-only IR
    with explicit warnings instead of pretending it has a complete graph.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        model_id: str,
        name: str,
        version: str,
        code_filename: str,
        code_path: Path,
        example_inputs: tuple[Any, ...] | None = None,
        max_nodes: int = 20_000,
        extra_warnings: list[dict[str, str]] | None = None,
    ):
        self.model = model.eval()
        self.model_id = model_id
        self.name = name
        self.version = version
        self.code_filename = code_filename
        self.code_path = Path(code_path).resolve()
        self.example_inputs = example_inputs
        self.max_nodes = max_nodes
        self.warnings: list[dict[str, str]] = list(extra_warnings or [])
        self.nodes: list[ModelNode] = []
        self.edges: list[ModelEdge] = []
        self.parameters: list[ParameterInfo] = []
        self.by_id: dict[str, ModelNode] = {}
        self.module_node_ids: dict[str, str] = {}
        self.call_module_targets: set[str] = set()
        self.fx_nodes: list[FxNode] = []
        self.fx_to_ir: dict[FxNode, str] = {}
        self.attempted_fx = False
        self.trace_ok = False
        self.shape_prop_ok = False
        self.trace_error: str | None = None
        self.top_inputs: list[TensorSpec] = []
        self.top_outputs: list[TensorSpec] = []
        self._next_edge_id = 0
        self._parameter_owner: dict[str, str] = {}
        self._parameter_counts: dict[str, int] = {}
        self._parameter_trainable: dict[str, bool] = {}

    def _warn(self, code: str, message: str, node_id: str | None = None) -> None:
        warning = {"code": code, "message": message}
        if node_id:
            warning["node_id"] = node_id
        self.warnings.append(warning)

    # ---------------------------------------------------------------- tracing

    def _trace(self) -> None:
        self.attempted_fx = True
        try:
            tracer = Tracer()
            tracer.record_stack_traces = True
            graph = tracer.trace(self.model)
            if len(list(graph.nodes)) > self.max_nodes:
                raise ParseFailure(
                    "MODEL_TOO_LARGE",
                    f"FX 图包含超过 {self.max_nodes} 个节点。",
                )
            self.graph_module = torch.fx.GraphModule(self.model, graph)
            self.fx_nodes = list(self.graph_module.graph.nodes)
            self.trace_ok = True
            self.call_module_targets = {
                str(node.target) for node in self.fx_nodes if node.op == "call_module"
            }
        except ParseFailure:
            raise
        except Exception as exc:
            self.trace_ok = False
            message = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
            self.trace_error = message[:400]
            looks_dynamic = any(
                token in message.lower()
                for token in ("control flow", "symbolically traced", "proxy", "for loop", "iteration")
            )
            self._warn(
                "DYNAMIC_CONTROL_FLOW" if looks_dynamic else "FX_TRACE_FAILED",
                f"FX 符号化失败，已回退为模块树：{self.trace_error}",
            )
            return

        if self.example_inputs is not None:
            try:
                ShapeProp(self.graph_module).propagate(*self.example_inputs)
                self.shape_prop_ok = True
            except Exception as exc:
                message = str(exc).strip().splitlines()[0] if str(exc).strip() else exc.__class__.__name__
                self._warn("SHAPE_PROP_FAILED", f"示例输入无法完成形状推断：{message[:260]}")
        else:
            self._warn("SHAPES_UNAVAILABLE", "模型未提供 example_inputs()，算子维度保持未知。")

    def _interface_inputs(self) -> list[TensorSpec]:
        try:
            signature = inspect.signature(self.model.forward)
        except (TypeError, ValueError):
            return []
        inputs: list[TensorSpec] = []
        for parameter in signature.parameters.values():
            if parameter.name in {"self", "args", "kwargs"}:
                continue
            if parameter.kind in {
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            }:
                continue
            inputs.append(
                TensorSpec(
                    name=parameter.name,
                    dtype="unknown",
                    shape=None,
                    shape_source="unknown",
                    role="input",
                )
            )
        return inputs

    # -------------------------------------------------------------- hierarchy

    def _classify_module_node(self, module: nn.Module, *, container: bool) -> str:
        return classify_pytorch_module(type(module).__name__, container=container)

    def _container(self, module: nn.Module) -> bool:
        return len(list(module.children())) > 0

    def _class_source(self, cls: type) -> dict[str, Any] | None:
        try:
            source_file = inspect.getsourcefile(cls)
            if not source_file or Path(source_file).resolve() != self.code_path:
                return None
            line = inspect.getsourcelines(cls)[1]
            return {
                "file": self.code_filename,
                "line": int(line),
                "symbol": cls.__name__,
                "kind": "class",
            }
        except (OSError, TypeError, ValueError):
            return None

    def _build_module_nodes(self) -> None:
        named_modules = dict(self.model.named_modules())
        for path, module in named_modules.items():
            if not path:
                continue
            class_name = type(module).__name__
            has_children = self._container(module)
            is_torch_module = type(module).__module__.startswith("torch.nn")
            kind = "op" if (not has_children and is_torch_module) else "module"
            parent_path = path.rpartition(".")[0]
            node_id = f"py:mod:{path}"
            node = ModelNode(
                id=node_id,
                name=path,
                op_type=class_name,
                category=self._classify_module_node(module, container=kind == "module"),
                kind=kind,
                parent_id=f"py:mod:{parent_path}" if parent_path else None,
                metadata={
                    "pytorch_module_path": path,
                    "class": class_name,
                    "pytorch_module": True,
                },
                source=self._class_source(type(module)),
            )
            self.module_node_ids[path] = node_id
            self._add_node(node)

    def _add_node(self, node: ModelNode) -> None:
        self.nodes.append(node)
        self.by_id[node.id] = node

    def _parent_from_stack(self, node: FxNode) -> str | None:
        stack = node.meta.get("nn_module_stack") or {}
        for path in reversed(list(stack.keys())):
            if not path:
                continue
            candidate = self.module_node_ids.get(str(path))
            if candidate and self.by_id[candidate].kind == "module":
                return candidate
        return None

    def _fx_source(self, node: FxNode) -> dict[str, Any] | None:
        trace = node.stack_trace
        if not trace:
            return None
        found: dict[str, Any] | None = None
        for path_text, line_text, symbol_text in re.findall(
            r'File "([^"]+)", line (\d+), in ([^\n]+)', trace
        ):
            try:
                if Path(path_text).resolve() == self.code_path:
                    found = {
                        "file": self.code_filename,
                        "line": int(line_text),
                        "kind": "call",
                        "symbol": symbol_text.strip(),
                    }
            except (OSError, ValueError):
                continue
        # The innermost user-code frame is the last one in a nested custom
        # module stack. This is the operation's actual forward call site.
        return found

    # ------------------------------------------------------------- FX → IR

    def _add_edge(self, source: str, target: str, tensor: str, target_port: int) -> None:
        self.edges.append(
            ModelEdge(
                id=f"py-edge:{self._next_edge_id}",
                source=source,
                target=target,
                tensor=tensor,
                source_port=0,
                target_port=target_port,
            )
        )
        self._next_edge_id += 1

    def _first_output(self, node: ModelNode, fallback_name: str) -> TensorSpec:
        if node.outputs:
            return node.outputs[0]
        return TensorSpec(name=f"{fallback_name}:out")

    def _integrate_fx(self) -> None:
        for order, fx_node in enumerate(self.fx_nodes):
            if fx_node.op == "placeholder":
                node_id = f"py:io:input:{fx_node.name}"
                spec = _spec_from_meta(fx_node.name, fx_node.meta, role="input")
                node = ModelNode(
                    id=node_id,
                    name=fx_node.name,
                    op_type="Input",
                    category="input",
                    kind="io",
                    io_role="input",
                    outputs=[spec],
                    metadata={"order_index": -1000 + order},
                )
                self._add_node(node)
                self.fx_to_ir[fx_node] = node_id
                self.top_inputs.append(spec)
                continue

            if fx_node.op == "output":
                preds = list(_flatten_nodes(fx_node.args))
                specs: list[TensorSpec] = []
                out_id = "py:io:output:0"
                for port, pred in enumerate(preds):
                    pred_ir = self.fx_to_ir.get(pred)
                    if pred_ir is None:
                        continue
                    source_node = self.by_id[pred_ir]
                    spec = self._first_output(source_node, pred.name).model_copy(
                        update={"role": "output"}
                    )
                    specs.append(spec)
                    self._add_edge(pred_ir, out_id, spec.name, port)
                out_node = ModelNode(
                    id=out_id,
                    name="output",
                    op_type="Output",
                    category="output",
                    kind="io",
                    io_role="output",
                    inputs=specs,
                    metadata={"order_index": 1_000_000 + order},
                )
                self._add_node(out_node)
                self.top_outputs = specs
                continue

            if fx_node.op == "get_attr":
                # Parameter-like leaves are tracked in the parameter table.
                continue

            if fx_node.op == "call_module":
                target = str(fx_node.target)
                node_id = self.module_node_ids.get(target)
                if node_id is None:
                    self._warn(
                        "UNKNOWN_CALL_MODULE",
                        f"FX 引用了未在 named_modules 中出现的模块：{target}",
                    )
                    continue
                node = self.by_id[node_id]
                is_first_call = "order_index" not in node.metadata
                if is_first_call:
                    node.metadata["order_index"] = order
                    node.metadata["fx_name"] = fx_node.name
                    node.outputs = [_spec_from_meta(f"{fx_node.name}:out", fx_node.meta)]
                    node.source = self._fx_source(fx_node) or node.source
                node.metadata["call_count"] = int(node.metadata.get("call_count", 0)) + 1
                current_id = node_id
            elif fx_node.op in {"call_function", "call_method"}:
                op_type = _target_name(fx_node.target, fx_node.op)
                current_id = f"py:fx:{fx_node.name}"
                parent_id = self._parent_from_stack(fx_node)
                node = ModelNode(
                    id=current_id,
                    name=fx_node.name,
                    op_type=op_type,
                    category=classify_pytorch_function(op_type),
                    kind="op",
                    parent_id=parent_id,
                    outputs=[_spec_from_meta(f"{fx_node.name}:out", fx_node.meta)],
                    attributes={"fx_op": fx_node.op, "target": str(fx_node.target)},
                    metadata={
                        "order_index": order,
                        "fx_name": fx_node.name,
                        "fx_op": fx_node.op,
                        "pytorch_module_path": parent_id.split("py:mod:", 1)[1]
                        if parent_id
                        else None,
                    },
                    source=self._fx_source(fx_node),
                )
                self._add_node(node)
                if node.category == "other":
                    self._warn(
                        "UNSUPPORTED_FX_OP",
                        f"FX 算子 {op_type} 未在内置分类中，保留原始节点并标为 other。",
                        node.id,
                    )
            else:
                self._warn("UNKNOWN_FX_OP_KIND", f"未知 FX 节点类型 {fx_node.op}，已跳过。")
                continue

            self.fx_to_ir[fx_node] = current_id
            call_module_first = fx_node.op == "call_module" and not is_first_call
            if call_module_first:
                continue

            input_specs: list[TensorSpec] = []
            predecessor_nodes = list(_flatten_nodes(fx_node.args)) + list(
                _flatten_nodes(fx_node.kwargs)
            )
            for port, pred in enumerate(predecessor_nodes):
                pred_id = self.fx_to_ir.get(pred)
                if pred_id is None:
                    continue
                source_node = self.by_id[pred_id]
                spec = self._first_output(source_node, pred.name)
                input_specs.append(spec.model_copy(update={"role": "activation"}))
                self._add_edge(pred_id, current_id, spec.name, port)
            node.inputs = input_specs

    # ------------------------------------------------------------ finalizing

    def _finalize_hierarchy(self) -> None:
        for node in self.nodes:
            node.children = []
        for node in self.nodes:
            if not node.parent_id:
                continue
            parent = self.by_id.get(node.parent_id)
            if parent is None or parent.kind != "module":
                self._warn(
                    "INVALID_PARENT",
                    f"节点 {node.name} 的父级 {node.parent_id} 不是模块节点，已提升为顶层。",
                )
                node.parent_id = None
                continue
            parent.children.append(node.id)

    def _descendant_ids(self, node: ModelNode) -> set[str]:
        result: set[str] = set()
        stack = list(node.children)
        while stack:
            child_id = stack.pop()
            if child_id in result:
                continue
            result.add(child_id)
            child = self.by_id.get(child_id)
            if child:
                stack.extend(child.children)
        return result

    def _build_parameters(self) -> None:
        for name, tensor in self.model.named_parameters():
            shape = [int(dim) for dim in tensor.shape]
            count = int(tensor.numel())
            owner_path = name.rpartition(".")[0]
            owner_id = self.module_node_ids.get(owner_path)
            self._parameter_owner[name] = owner_id or ""
            self._parameter_counts[name] = count
            self._parameter_trainable[name] = bool(tensor.requires_grad)
            self.parameters.append(
                ParameterInfo(
                    name=name,
                    dtype=_dtype_name(tensor.dtype),
                    shape=shape,
                    count=count,
                    consumers=[owner_id] if owner_id else [],
                )
            )
            if owner_id is None:
                self._warn(
                    "UNOWNED_PARAMETER",
                    f"参数 {name} 无法归属到命名模块，仍计入总参数量。",
                )

        for path, node_id in self.module_node_ids.items():
            node = self.by_id[node_id]
            if node.kind == "module":
                descendants = self._descendant_ids(node)
                member_ids = descendants | {node_id}
                weight_names = [
                    name
                    for name, owner_id in self._parameter_owner.items()
                    if owner_id in member_ids
                ]
            else:
                weight_names = [
                    name for name, owner_id in self._parameter_owner.items() if owner_id == node_id
                ]
            if not weight_names:
                continue
            node.parameters = NodeParameters(
                total=sum(self._parameter_counts[name] for name in weight_names),
                trainable=sum(
                    self._parameter_counts[name]
                    for name in weight_names
                    if self._parameter_trainable[name]
                ),
                weight_names=weight_names,
            )

    def _build_container_boundaries(self) -> None:
        for node in self.nodes:
            if node.kind != "module":
                continue
            descendants = self._descendant_ids(node)
            member_ids = descendants | {node.id}
            boundary_inputs: list[TensorSpec] = []
            boundary_outputs: list[TensorSpec] = []
            seen_inputs: set[str] = set()
            seen_outputs: set[str] = set()
            for edge in self.edges:
                if edge.target in descendants and edge.source not in member_ids:
                    source_spec = self._first_output(self.by_id[edge.source], edge.source)
                    if source_spec.name not in seen_inputs:
                        seen_inputs.add(source_spec.name)
                        boundary_inputs.append(
                            source_spec.model_copy(update={"role": "activation"})
                        )
                if edge.source in descendants and edge.target not in member_ids:
                    source_spec = self._first_output(self.by_id[edge.source], edge.source)
                    matched = next(
                        (tensor for tensor in self.by_id[edge.source].outputs if tensor.name == edge.tensor),
                        source_spec,
                    )
                    if matched.name not in seen_outputs:
                        seen_outputs.add(matched.name)
                        boundary_outputs.append(matched.model_copy(update={"role": "activation"}))
            node.inputs = boundary_inputs
            node.outputs = boundary_outputs

    def _fallback_tree(self) -> None:
        for spec in self._interface_inputs():
            node_id = f"py:io:input:{spec.name}"
            node = ModelNode(
                id=node_id,
                name=spec.name,
                op_type="Input",
                category="input",
                kind="io",
                io_role="input",
                outputs=[spec],
            )
            self._add_node(node)
            self.top_inputs.append(spec)

    def build(self) -> ModelIR:
        self._trace()
        self._build_module_nodes()
        if self.trace_ok:
            self._integrate_fx()
        else:
            self._fallback_tree()
        self._finalize_hierarchy()
        self._build_parameters()
        if self.trace_ok:
            self._build_container_boundaries()
        if self.example_inputs is not None:
            shapes_status = "example_inputs" if self.shape_prop_ok else "unavailable"
        else:
            shapes_status = "unavailable"
        summary = ModelSummary(
            node_count=sum(node.kind == "op" for node in self.nodes),
            module_count=sum(node.kind == "module" for node in self.nodes),
            edge_count=len(self.edges),
            parameter_count=len(self.parameters),
            total_parameters=sum(parameter.count for parameter in self.parameters),
            input_count=len(self.top_inputs),
            output_count=len(self.top_outputs),
        )
        return ModelIR(
            model_id=self.model_id,
            name=self.name,
            framework="pytorch",
            format="pytorch",
            version=self.version,
            nodes=self.nodes,
            edges=self.edges,
            inputs=self.top_inputs,
            outputs=self.top_outputs,
            parameters=self.parameters,
            summary=summary,
            metadata={
                "parser": "pytorch-fx-parser/0.2",
                "torch_version": torch.__version__,
                "trace_status": "fx" if self.trace_ok else "tree_fallback",
                "trace_error": self.trace_error,
                "shape_status": shapes_status,
                "source_filename": self.code_filename,
                "warnings": self.warnings,
            },
        )
