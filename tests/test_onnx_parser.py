from __future__ import annotations

import math

import pytest
from onnx import TensorProto, helper

from backend.core.errors import ParseFailure
from backend.parsers.onnx_parser import OnnxGraphParser, classify_op
from backend.schemas.model_ir import ModelSummary
from backend.schemas.validation import IRValidationError, validate_model_ir


def parse(model, **overrides):
    kwargs = {
        "model_id": "transformer_demo",
        "name": "Transformer Demo",
        "version": "v1",
    }
    kwargs.update(overrides)
    return OnnxGraphParser(model, **kwargs).build()


def tiny_graph_with_missing_value_info():
    """Add → Relu with no value_info for the intermediate tensor."""

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    node_add = helper.make_node("Add", ["x", "y"], ["hidden"], name="add")
    node_relu = helper.make_node("Relu", ["hidden"], ["out"], name="relu")
    graph = helper.make_graph([node_add, node_relu], "no_value_info", [x, y], [out])
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )


def unknown_shape_model():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [2, 3])
    custom = helper.make_node(
        "Mystery", ["x"], ["hidden"], name="custom", domain="com.example"
    )
    relu = helper.make_node("Relu", ["hidden"], ["out"], name="relu")
    graph = helper.make_graph([custom, relu], "unknown_shape", [x], [out])
    return helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.example", 1)],
        ir_version=8,
    )


def test_demo_summary_matches_the_onnx_file(demo_model):
    ir = parse(demo_model)
    validate_model_ir(ir)
    initializer_count = len(demo_model.graph.initializer)
    initializer_total = sum(
        math.prod([int(dim) for dim in tensor.dims]) if tensor.dims else 1
        for tensor in demo_model.graph.initializer
    )
    assert ir.schema_version == "0.1"
    assert ir.framework == "onnx"
    assert ir.summary == ModelSummary(
        node_count=36,
        module_count=6,
        edge_count=45,
        parameter_count=initializer_count,
        total_parameters=initializer_total,
        input_count=1,
        output_count=1,
    )
    assert ir.summary.node_count == len(demo_model.graph.node)
    assert ir.summary.total_parameters == 40514
    assert ir.metadata["opset"] == 17
    assert ir.metadata["warnings"] == []


def test_node_ids_edges_and_hierarchy_are_consistent(demo_model):
    ir = parse(demo_model)
    ids = [node.id for node in ir.nodes]
    assert len(ids) == len(set(ids))
    node_by_id = {node.id: node for node in ir.nodes}
    assert all(edge.source in node_by_id for edge in ir.edges)
    assert all(edge.target in node_by_id for edge in ir.edges)
    assert all(edge.source != edge.target for edge in ir.edges)
    for node in ir.nodes:
        if node.parent_id:
            parent = node_by_id[node.parent_id]
            assert parent.kind == "module"
            assert node.id in parent.children
        for child_id in node.children:
            assert node_by_id[child_id].parent_id == node.id
    validate_model_ir(ir)


def test_shapes_dtypes_and_shape_sources_are_preserved(demo_model):
    ir = parse(demo_model)
    by_id = {node.id: node for node in ir.nodes}
    token_input = by_id["io:input:0"].outputs[0]
    assert token_input.name == "token_ids"
    assert token_input.shape == ["batch", 8]
    assert token_input.dtype == "int64"
    assert token_input.shape_source == "declared"

    softmax = by_id["op:8"]
    assert softmax.op_type == "Softmax"
    assert softmax.outputs[0].shape == ["batch", 8, 8]
    assert softmax.outputs[0].dtype == "float32"
    assert softmax.outputs[0].shape_source == "declared"

    output = next(node for node in ir.nodes if node.kind == "io" and node.io_role == "output")
    assert output.inputs[0].shape == ["batch", 8, 32]
    assert output.inputs[0].role == "output"


def test_shape_inference_fills_missing_declared_shape():
    ir = parse(tiny_graph_with_missing_value_info())
    add = next(node for node in ir.nodes if node.kind == "op" and node.op_type == "Add")
    assert add.outputs[0].name == "hidden"
    assert add.outputs[0].shape == [2, 3]
    assert add.outputs[0].shape_source == "inferred"


def test_unknown_shapes_are_not_fabricated():
    ir = parse(unknown_shape_model())
    custom = next(node for node in ir.nodes if node.kind == "op" and node.op_type == "Mystery")
    assert custom.outputs[0].name == "hidden"
    assert custom.outputs[0].shape is None
    assert custom.outputs[0].dtype == "unknown"
    assert custom.outputs[0].shape_source == "unknown"
    assert custom.category == "other"


def test_parameter_extraction_distinguishes_weights_from_activations(demo_model):
    ir = parse(demo_model)
    by_id = {node.id: node for node in ir.nodes}
    q_proj = by_id["op:2"]
    assert q_proj.parameters is not None
    assert q_proj.parameters.total == 48 * 48
    assert q_proj.parameters.trainable is None
    assert q_proj.parameters.weight_names == ["layer0.q_proj.weight"]
    assert q_proj.inputs[0].role == "activation"
    assert q_proj.inputs[1].role == "parameter"

    parameter = next(item for item in ir.parameters if item.name == "layer0.q_proj.weight")
    assert parameter.shape == [48, 48]
    assert parameter.dtype == "float32"
    assert parameter.count == 48 * 48
    assert parameter.consumers == ["op:2"]
    assert by_id["op:1"].inputs[0].role == "activation"
    assert all(item.role == "parameter" for item in by_id["op:1"].inputs[1:])


def test_attention_ffn_and_blocks_are_nested_inferred_modules(demo_model):
    ir = parse(demo_model)
    modules = {node.id: node for node in ir.nodes if node.kind == "module"}
    assert set(modules) == {
        "module:attention:1",
        "module:attention:2",
        "module:ffn:1",
        "module:ffn:2",
        "module:block:1",
        "module:block:2",
    }
    attention = modules["module:attention:1"]
    assert attention.name == "Attention"
    assert attention.children == ["op:6", "op:7", "op:8", "op:9"]
    assert attention.parent_id == "module:block:1"
    assert attention.metadata["inferred"] is True
    assert "Softmax" in attention.metadata["evidence"]
    assert [tensor.name for tensor in attention.inputs] == ["l0.q", "l0.k_transposed", "l0.v"]
    assert [tensor.name for tensor in attention.outputs] == ["l0.attn_out"]
    assert attention.parameters is not None
    assert attention.parameters.weight_names == ["l0.scale"]

    ffn = modules["module:ffn:1"]
    assert ffn.children == ["op:13", "op:14", "op:15"]
    assert ffn.parent_id == "module:block:1"
    assert ffn.outputs[0].name == "l0.ffn_out"

    roots = [node for node in modules.values() if node.parent_id is None]
    assert {node.id for node in roots} == {"module:block:1", "module:block:2"}
    block = modules["module:block:1"]
    assert block.name == "Transformer block"
    assert len(block.children) == 12
    assert block.inputs[0].name == "token_embedding"
    assert block.outputs[0].name == "l0.norm3"
    assert "module:attention:1" in block.children
    assert "module:ffn:1" in block.children
    assert block.metadata["inferred"] is True


def test_directed_connections_and_residual_edges_survive_inference(demo_model):
    ir = parse(demo_model)
    triples = {(edge.source, edge.target, edge.tensor) for edge in ir.edges}
    assert ("op:0", "op:1", "token_embedding") in triples
    assert ("op:2", "op:6", "l0.q") in triples
    assert ("op:10", "op:11", "l0.projected") in triples
    assert ("op:0", "op:11", "token_embedding") in triples
    assert ("op:11", "op:12", "l0.residual1") in triples
    assert ("op:33", "op:34", "l1.residual2") in triples
    assert any(edge.source == "op:35" and edge.tensor == "logits" for edge in ir.edges)
    residual = next(node for node in ir.nodes if node.id == "op:11")
    assert len(residual.inputs) == 2
    assert residual.category == "elementwise"


def test_common_operator_categories_are_recognized():
    assert classify_op("MatMul") == "linear"
    assert classify_op("Softmax") == "activation"
    assert classify_op("LayerNormalization") == "normalization"
    assert classify_op("Gather") == "embedding"
    assert classify_op("Add") == "elementwise"
    assert classify_op("UnknownOp") == "other"


def test_fused_attention_op_is_not_expanded_into_fabricated_children():
    q = helper.make_tensor_value_info("q", TensorProto.FLOAT, [1, 2, 4])
    k = helper.make_tensor_value_info("k", TensorProto.FLOAT, [1, 2, 4])
    v = helper.make_tensor_value_info("v", TensorProto.FLOAT, [1, 2, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, 4])
    fused = helper.make_node("Attention", ["q", "k", "v"], ["out"], name="fused_attention")
    graph = helper.make_graph([fused], "fused_attention", [q, k, v], [out])
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 23)],
        ir_version=11,
    )

    ir = parse(model)
    assert ir.summary.module_count == 0
    node = next(item for item in ir.nodes if item.kind == "op")
    assert node.op_type == "Attention"
    assert node.category == "attention"
    assert node.children == []


def test_parser_rejects_graph_over_node_limit(demo_model):
    with pytest.raises(ParseFailure) as exc_info:
        OnnxGraphParser(
            demo_model,
            model_id="demo",
            name="Demo",
            version="v1",
            max_nodes=10,
        )
    assert exc_info.value.code == "MODEL_TOO_LARGE"
    assert "10" in exc_info.value.message


def test_validation_rejects_broken_edges_and_duplicate_ids(demo_model):
    ir = parse(demo_model)

    broken_edge = ir.model_copy(deep=True)
    broken_edge.edges[0].target = "does-not-exist"
    with pytest.raises(IRValidationError, match="missing"):
        validate_model_ir(broken_edge)

    duplicate = ir.model_copy(deep=True)
    duplicate.nodes[1].id = duplicate.nodes[0].id
    with pytest.raises(IRValidationError, match="duplicate"):
        validate_model_ir(duplicate)

    broken_parent = ir.model_copy(deep=True)
    attention = next(node for node in broken_parent.nodes if node.id == "module:attention:1")
    attention.parent_id = "missing-parent"
    with pytest.raises(IRValidationError, match="missing parent"):
        validate_model_ir(broken_parent)
