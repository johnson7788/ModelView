from __future__ import annotations

import inspect
import math
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

import torch
from torch import nn

from backend.schemas.trace import (
    TraceAttention,
    TraceAttentionHead,
    TraceEvent,
    TraceParameterSummary,
    TraceRun,
    TraceTensor,
    TraceTensorStats,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).removeprefix("torch.")


def _iter_tensors(value: Any) -> Iterable[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)


def _safe_float(value: Any, digits: int = 6) -> float | None:
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _tensor_stats(tensor: torch.Tensor) -> TraceTensorStats | None:
    """Aggregate real activation values without persisting the full tensor."""

    if tensor.numel() == 0 or not torch.is_floating_point(tensor):
        return None
    if tensor.numel() > 2_000_000:
        return None
    try:
        flat = tensor.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        finite = flat[torch.isfinite(flat)]
        if finite.numel() == 0:
            return None
        sample = [_safe_float(value) for value in finite[:24].tolist()]
        return TraceTensorStats(
            mean=_safe_float(finite.mean().item()),
            std=_safe_float(finite.std(unbiased=False).item()),
            min=_safe_float(finite.min().item()),
            max=_safe_float(finite.max().item()),
            abs_mean=_safe_float(finite.abs().mean().item()),
            sample=[value for value in sample if value is not None],
        )
    except Exception:
        return None


def _observe(value: Any, *, prefix: str, names: list[str] | None = None) -> list[TraceTensor]:
    observations: list[TraceTensor] = []
    for index, tensor in enumerate(_iter_tensors(value)):
        observations.append(
            TraceTensor(
                tensor_ref=f"{prefix}:{index}",
                name=names[index] if names and index < len(names) else None,
                dtype=_dtype_name(tensor),
                shape=list(tensor.shape),
                numel=int(tensor.numel()),
                requires_grad=bool(tensor.requires_grad),
                stats=_tensor_stats(tensor),
            )
        )
    return observations


def _attention_capture(
    event: TraceEvent,
    module: nn.Module,
    output: Any,
) -> TraceAttention | None:
    """Best-effort capture of attention probabilities for one module call.

    Supported shapes are (batch, heads, queries, keys) and (batch, queries,
    keys). Modules without probability outputs are simply unavailable and are
    surfaced as such by the analysis view.
    """

    class_name = type(module).__name__.lower()
    is_attention = "attention" in class_name or isinstance(module, nn.MultiheadAttention)
    if not is_attention:
        return None
    weight_tensor: torch.Tensor | None = None
    if isinstance(output, (tuple, list)) and len(output) >= 2 and isinstance(
        output[1], torch.Tensor
    ):
        candidate = output[1]
        if candidate.ndim in (3, 4) and candidate.shape[-1] == candidate.shape[-2]:
            weight_tensor = candidate
    if weight_tensor is None:
        for candidate in _iter_tensors(output):
            if candidate.ndim == 4 and candidate.shape[-1] == candidate.shape[-2]:
                weight_tensor = candidate
                break
    if weight_tensor is None or weight_tensor.numel() == 0:
        return None
    try:
        sample = weight_tensor[0].detach().to(device="cpu", dtype=torch.float32)
        if weight_tensor.ndim == 3:
            # (queries, keys) => single head (1, queries, keys)
            sample = sample.unsqueeze(0)
        if sample.ndim != 3:
            return None
        num_heads, query_length, key_length = (int(value) for value in sample.shape)
        if num_heads > 16 or query_length > 64 or key_length > 64:
            return None
        heads: list[TraceAttentionHead] = []
        for head_index in range(num_heads):
            values = [
                [_safe_float(value, 5) or 0.0 for value in row.tolist()]
                for row in sample[head_index]
            ]
            heads.append(TraceAttentionHead(head_index=head_index, values=values))
        return TraceAttention(
            event_id=event.event_id,
            node_id=event.node_id,
            module_path=event.module_path,
            module_class=event.module_class,
            call_index=event.call_index,
            num_heads=num_heads,
            query_length=query_length,
            key_length=key_length,
            heads=heads,
        )
    except Exception:
        return None


def _parameter_summary(model: nn.Module) -> TraceParameterSummary:
    unique = list(model.named_parameters())
    every_name = list(model.named_parameters(remove_duplicate=False))
    total = sum(parameter.numel() for _, parameter in unique)
    trainable = sum(
        parameter.numel() for _, parameter in unique if parameter.requires_grad
    )
    return TraceParameterSummary(
        total=int(total),
        trainable=int(trainable),
        frozen=int(total - trainable),
        unique_tensors=len({id(parameter) for _, parameter in unique}),
        shared_aliases=max(0, len(every_name) - len(unique)),
    )


def _input_names(model: nn.Module, count: int) -> list[str]:
    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return [f"input[{index}]" for index in range(count)]
    names = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.name != "self"
        and parameter.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if len(names) < count:
        names.extend(f"input[{index}]" for index in range(len(names), count))
    return names


def collect_forward_trace(
    model: nn.Module,
    inputs: tuple[Any, ...],
    *,
    model_id: str,
    model_name: str,
    model_version: str,
    mode: str = "inference",
) -> TraceRun:
    """Run one forward pass with temporary PyTorch forward hooks.

    The returned TraceRun only contains dtype/shape/order summaries and is
    persisted separately from static Model IR data. Hooks are removed in a
    ``finally`` block for both success and failure paths.
    """

    if mode != "inference":
        raise ValueError(f"unsupported trace mode: {mode}")

    model.eval()
    trace_id = uuid.uuid4().hex[:12]
    created_at = _utc_now()
    run_start = time.perf_counter()
    run_start_ns = time.perf_counter_ns()
    events_by_id: dict[str, TraceEvent] = {}
    pending: dict[str, list[tuple[str, int]]] = {}
    active_stack: list[str] = []
    counters: dict[str, int] = {}
    attention_captures: list[TraceAttention] = []
    handles: list[Any] = []
    sequence = 0
    failed_error: str | None = None
    parameter_summary = _parameter_summary(model)

    def make_pre_hook(module_path: str):
        def pre_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
            nonlocal sequence
            event_id = f"e{sequence:04d}"
            call_index = counters.get(module_path, 0) + 1
            counters[module_path] = call_index
            parent_event_id = active_stack[-1] if active_stack else None
            event = TraceEvent(
                event_id=event_id,
                sequence=sequence,
                node_id=f"py:mod:{module_path}",
                module_path=module_path,
                module_class=type(module).__name__,
                call_index=call_index,
                call_key=f"py:mod:{module_path}#{call_index}",
                parent_event_id=parent_event_id,
                inputs=_observe(
                    (args, kwargs),
                    prefix=f"{event_id}:in",
                ),
                start_ms=round((time.perf_counter_ns() - run_start_ns) / 1_000_000, 4),
                is_leaf=len(list(module.children())) == 0,
            )
            events_by_id[event_id] = event
            pending.setdefault(module_path, []).append(
                (event_id, time.perf_counter_ns())
            )
            active_stack.append(event_id)
            sequence += 1

        return pre_hook

    def make_post_hook(module_path: str):
        def post_hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
        ):
            stack_for_path = pending.get(module_path)
            if not stack_for_path:
                return
            event_id, started_ns = stack_for_path.pop()
            event = events_by_id[event_id]
            event.duration_ms = round(
                (time.perf_counter_ns() - started_ns) / 1_000_000, 4
            )
            event.outputs = _observe(output, prefix=f"{event_id}:out")
            captured = _attention_capture(event, module, output)
            if captured is not None:
                attention_captures.append(captured)
            if event_id in active_stack:
                active_stack.remove(event_id)

        return post_hook

    try:
        for module_path, module in model.named_modules():
            if not module_path:
                continue
            handles.append(
                module.register_forward_pre_hook(
                    make_pre_hook(module_path), with_kwargs=True
                )
            )
            handles.append(
                module.register_forward_hook(
                    make_post_hook(module_path), with_kwargs=True
                )
            )

        input_names = _input_names(model, len(inputs))
        run_inputs = _observe(inputs, prefix="run:in", names=input_names)
        run_outputs: list[TraceTensor] = []
        with torch.inference_mode():
            output = model(*inputs)
        run_outputs = _observe(output, prefix="run:out")
    except Exception as exc:  # failure is represented as a persisted trace record
        message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        failed_error = f"{exc.__class__.__name__}: {message[:500]}" if message else exc.__class__.__name__
        run_inputs = _observe(inputs, prefix="run:in", names=_input_names(model, len(inputs)))
        run_outputs = []
    finally:
        # Removal is unconditional: no hook may leak into a later request.
        for handle in handles:
            handle.remove()

    events = sorted(events_by_id.values(), key=lambda event: event.sequence)
    event_sequence = {event.event_id: event.sequence for event in events}
    attention_captures.sort(key=lambda capture: event_sequence.get(capture.event_id, 0))
    total_ms = round((time.perf_counter() - run_start) * 1000, 3)
    return TraceRun(
        id=trace_id,
        model_id=model_id,
        model_name=model_name,
        model_version=model_version,
        mode="inference",
        input_source="example_inputs",
        status="failed" if failed_error else "completed",
        created_at=created_at,
        duration_ms=total_ms,
        event_count=len(events),
        inputs=run_inputs,
        outputs=run_outputs,
        events=events,
        attention=attention_captures,
        parameter_summary=parameter_summary,
        error=failed_error,
    )
