from __future__ import annotations

import inspect
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable

import torch
from torch import nn

from backend.schemas.trace import TraceEvent, TraceRun, TraceTensor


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


def _observe(
    value: Any, *, prefix: str, names: list[str] | None = None
) -> list[TraceTensor]:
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
            )
        )
    return observations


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
    handles: list[Any] = []
    sequence = 0
    failed_error: str | None = None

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
        error=failed_error,
    )
