from __future__ import annotations

from backend.schemas.model_ir import ModelIR


class IRValidationError(ValueError):
    """Raised when a parsed model violates Model IR invariants."""


def _require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_model_ir(ir: ModelIR) -> None:
    """Validate references and hierarchy before an IR is persisted or rendered."""

    errors: list[str] = []
    ids = [node.id for node in ir.nodes]
    if len(set(ids)) != len(ids):
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        raise IRValidationError(f"duplicate node ids: {', '.join(duplicates[:10])}")
    node_by_id = {node.id: node for node in ir.nodes}

    for node in ir.nodes:
        if node.kind == "io":
            _require(node.parent_id is None, f"io node {node.id} must be top-level", errors)
        if node.kind != "module":
            _require(not node.children, f"non-module {node.id} has children", errors)
        if node.parent_id is not None:
            parent = node_by_id.get(node.parent_id)
            _require(parent is not None, f"{node.id} has missing parent {node.parent_id}", errors)
            if parent is not None:
                _require(parent.kind == "module", f"{node.id} parent is not a module", errors)
                _require(
                    node.id in parent.children,
                    f"{node.id} parent {parent.id} does not list it as a child",
                    errors,
                )
        for child_id in node.children:
            child = node_by_id.get(child_id)
            _require(child is not None, f"{node.id} child {child_id} is missing", errors)
            if child is not None:
                _require(child.parent_id == node.id, f"{child_id} does not point back to {node.id}", errors)

        seen: set[str] = set()
        parent = node.parent_id
        while parent is not None:
            _require(parent not in seen, f"cycle in module hierarchy at {node.id}", errors)
            if parent in seen or parent not in node_by_id:
                break
            seen.add(parent)
            parent = node_by_id[parent].parent_id

    for edge in ir.edges:
        _require(edge.source in node_by_id, f"edge {edge.id} source {edge.source} is missing", errors)
        _require(edge.target in node_by_id, f"edge {edge.id} target {edge.target} is missing", errors)
        _require(edge.source != edge.target, f"edge {edge.id} is a self-loop", errors)

    _require(
        ir.summary.node_count == sum(node.kind == "op" for node in ir.nodes),
        "summary.node_count does not match nodes",
        errors,
    )
    _require(
        ir.summary.module_count == sum(node.kind == "module" for node in ir.nodes),
        "summary.module_count does not match nodes",
        errors,
    )
    _require(ir.summary.edge_count == len(ir.edges), "summary.edge_count does not match edges", errors)
    _require(
        ir.summary.parameter_count == len(ir.parameters),
        "summary.parameter_count does not match parameters",
        errors,
    )
    _require(
        ir.summary.total_parameters == sum(parameter.count for parameter in ir.parameters),
        "summary.total_parameters does not match parameters",
        errors,
    )

    if errors:
        raise IRValidationError("; ".join(errors[:8]))
