"""Build a small, self-contained Transformer-like ONNX model.

The graph is deliberately unfused inside Attention and FFN so the V0.1 parser can
show their real internal operators. It is a demo model for structure inspection,
not a trained language model.

Run from the repository root:
    .venv/bin/python examples/transformer/generate_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


VOCAB = 32
SEQ = 8
D_MODEL = 48
HIDDEN = 96
LAYERS = 2


def build_demo_model() -> onnx.ModelProto:
    rng = np.random.default_rng(2026)
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    value_info: list[onnx.ValueInfoProto] = []
    shapes: dict[str, list[str | int]] = {}

    def weight(name: str, array: np.ndarray) -> None:
        initializers.append(numpy_helper.from_array(np.asarray(array, dtype=np.float32), name))

    def tensor_info(name: str, shape: list[str | int]) -> None:
        shapes[name] = shape
        value_info.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))

    def emit(
        op_type: str,
        inputs: list[str],
        output: str,
        shape: list[str | int],
        name: str,
        **attrs: object,
    ) -> None:
        nodes.append(helper.make_node(op_type, inputs, [output], name=name, **attrs))
        tensor_info(output, shape)

    def linear(
        x: str,
        layer: int,
        label: str,
        output: str,
        in_dim: int,
        out_dim: int,
        shape: list[str | int],
    ) -> None:
        weight(f"layer{layer}.{label}.weight", rng.normal(0, 0.02, (in_dim, out_dim)))
        emit(
            "MatMul",
            [x, f"layer{layer}.{label}.weight"],
            output,
            shape,
            f"L{layer + 1} · {label}",
        )

    def layer_norm(
        x: str, layer: int, slot: str, output: str
    ) -> None:
        prefix = f"layer{layer}.{slot}"
        weight(f"{prefix}.weight", np.ones(D_MODEL))
        weight(f"{prefix}.bias", np.zeros(D_MODEL))
        emit(
            "LayerNormalization",
            [x, f"{prefix}.weight", f"{prefix}.bias"],
            output,
            ["batch", SEQ, D_MODEL],
            f"L{layer + 1} · {slot}",
            axis=-1,
            epsilon=1e-5,
        )

    weight("token_embedding.weight", rng.normal(0, 0.05, (VOCAB, D_MODEL)))

    x = "token_embedding"
    emit(
        "Gather",
        ["token_ids", "token_embedding.weight"],
        x,
        ["batch", SEQ, D_MODEL],
        "Token embedding",
        axis=0,
    )
    for layer in range(LAYERS):
        prefix = f"l{layer}"
        norm1 = f"{prefix}.norm1"
        layer_norm(x, layer, "norm1", norm1)
        q, k, v = f"{prefix}.q", f"{prefix}.k", f"{prefix}.v"
        linear(norm1, layer, "q_proj", q, D_MODEL, D_MODEL, ["batch", SEQ, D_MODEL])
        linear(norm1, layer, "k_proj", k, D_MODEL, D_MODEL, ["batch", SEQ, D_MODEL])
        linear(norm1, layer, "v_proj", v, D_MODEL, D_MODEL, ["batch", SEQ, D_MODEL])

        k_t = f"{prefix}.k_transposed"
        emit(
            "Transpose",
            [k],
            k_t,
            ["batch", D_MODEL, SEQ],
            f"L{layer + 1} · Key transpose",
            perm=[0, 2, 1],
        )
        qk = f"{prefix}.qk"
        emit(
            "MatMul",
            [q, k_t],
            qk,
            ["batch", SEQ, SEQ],
            f"L{layer + 1} · Q × Kᵀ",
        )
        weight(f"{prefix}.scale", np.array(1.0 / np.sqrt(D_MODEL), dtype=np.float32))
        scaled = f"{prefix}.scaled_scores"
        emit(
            "Mul",
            [qk, f"{prefix}.scale"],
            scaled,
            ["batch", SEQ, SEQ],
            f"L{layer + 1} · Scale",
        )
        probs = f"{prefix}.probs"
        emit(
            "Softmax",
            [scaled],
            probs,
            ["batch", SEQ, SEQ],
            f"L{layer + 1} · Softmax",
            axis=-1,
        )
        attn_out = f"{prefix}.attn_out"
        emit(
            "MatMul",
            [probs, v],
            attn_out,
            ["batch", SEQ, D_MODEL],
            f"L{layer + 1} · Attention × V",
        )
        projected = f"{prefix}.projected"
        linear(
            attn_out,
            layer,
            "out_proj",
            projected,
            D_MODEL,
            D_MODEL,
            ["batch", SEQ, D_MODEL],
        )
        residual1 = f"{prefix}.residual1"
        emit(
            "Add",
            [x, projected],
            residual1,
            ["batch", SEQ, D_MODEL],
            f"L{layer + 1} · Residual after attention",
        )
        norm2 = f"{prefix}.norm2"
        layer_norm(residual1, layer, "norm2", norm2)
        ffn_hidden = f"{prefix}.ffn_hidden"
        linear(norm2, layer, "ffn_up", ffn_hidden, D_MODEL, HIDDEN, ["batch", SEQ, HIDDEN])
        activated = f"{prefix}.ffn_activated"
        emit(
            "Relu",
            [ffn_hidden],
            activated,
            ["batch", SEQ, HIDDEN],
            f"L{layer + 1} · Relu",
        )
        ffn_out = f"{prefix}.ffn_out"
        linear(activated, layer, "ffn_down", ffn_out, HIDDEN, D_MODEL, ["batch", SEQ, D_MODEL])
        residual2 = f"{prefix}.residual2"
        emit(
            "Add",
            [norm2, ffn_out],
            residual2,
            ["batch", SEQ, D_MODEL],
            f"L{layer + 1} · Residual after FFN",
        )
        x = f"{prefix}.norm3"
        layer_norm(residual2, layer, "norm3", x)

    weight("head.weight", rng.normal(0, 0.02, (D_MODEL, VOCAB)))
    emit(
        "MatMul",
        [x, "head.weight"],
        "logits",
        ["batch", SEQ, VOCAB],
        "Prediction head",
    )

    graph = helper.make_graph(
        nodes,
        "modelview_transformer_demo",
        inputs=[helper.make_tensor_value_info("token_ids", TensorProto.INT64, ["batch", SEQ])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", SEQ, VOCAB])],
        initializer=initializers,
        value_info=value_info,
        doc_string="Two tiny pre-norm Transformer blocks with unfused Attention and FFN for ModelView Studio.",
    )
    model = helper.make_model(
        graph,
        producer_name="modelview-studio-example",
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    model.doc_string = "ModelView Studio V0.1 structural demo — not a trained model."
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("transformer_demo.onnx"),
    )
    args = parser.parse_args()
    model = build_demo_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, {len(model.graph.node)} nodes)")


if __name__ == "__main__":
    main()
