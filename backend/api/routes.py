from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, Request, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.schemas.api import (
    ArchitectureImportRequest,
    ExampleListResponse,
    HealthResponse,
    ModelListResponse,
    ModelRecord,
    ModelSourceResponse,
)
from backend.schemas.model_ir import ModelIR
from backend.schemas.trace import TraceListResponse, TraceRequest, TraceRun
from backend.service import ModelService


router = APIRouter()


def _service(request: Request) -> ModelService:
    return request.app.state.service


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@router.get("/models", response_model=ModelListResponse)
async def list_models(request: Request) -> ModelListResponse:
    items = _service(request).list_models()
    return ModelListResponse(items=items, total=len(items))


@router.post("/models", response_model=ModelRecord, status_code=201)
async def upload_model(
    request: Request,
    file: Annotated[UploadFile, File(description="ONNX model file")],
    name: Annotated[str | None, Form()] = None,
    version: Annotated[str | None, Form()] = None,
) -> ModelRecord:
    return await _service(request).save_upload(file, name, version)


@router.post("/models/pytorch", response_model=ModelRecord, status_code=201)
async def upload_pytorch_model(
    request: Request,
    code: Annotated[UploadFile | None, File(description="PyTorch model definition .py")] = None,
    config: Annotated[UploadFile | None, File(description="Optional JSON config")] = None,
    weights: Annotated[UploadFile | None, File(description="Optional .safetensors or weights_only .pt")] = None,
    name: Annotated[str | None, Form()] = None,
    version: Annotated[str | None, Form()] = None,
) -> ModelRecord:
    return await _service(request).save_pytorch_upload(code, config, weights, name, version)


@router.post("/architecture/import", response_model=ModelRecord)
async def import_architecture_from_hub(
    request: Request, payload: ArchitectureImportRequest
) -> ModelRecord:
    return await run_in_threadpool(_service(request).import_hub_architecture, payload)


@router.get("/examples", response_model=ExampleListResponse)
async def list_examples(request: Request) -> ExampleListResponse:
    items = _service(request).list_examples()
    return ExampleListResponse(items=items, total=len(items))


@router.post("/examples/{slug}/import", response_model=ModelRecord)
async def import_example(slug: str, request: Request) -> ModelRecord:
    return _service(request).import_example(slug)


@router.get("/models/{model_id}", response_model=ModelRecord)
async def get_model(model_id: str, request: Request) -> ModelRecord:
    return _service(request).get_model_or_404(model_id)


@router.post("/models/{model_id}/parse", response_model=ModelRecord, status_code=202)
async def parse_model(
    model_id: str, request: Request, background_tasks: BackgroundTasks
) -> ModelRecord:
    service = _service(request)
    record = service.get_model_or_404(model_id)
    if record.format == "architecture" and record.parse_status == "parsed":
        return record
    if record.parse_status == "parsing":
        return record
    record = service.mark_parsing(model_id)
    background_tasks.add_task(service.parse_model, model_id)
    return record


@router.get("/models/{model_id}/ir", response_model=ModelIR)
async def get_model_ir(model_id: str, request: Request) -> ModelIR:
    return _service(request).get_ir_or_409(model_id)


@router.get("/models/{model_id}/source", response_model=ModelSourceResponse)
async def get_model_source(model_id: str, request: Request) -> ModelSourceResponse:
    return ModelSourceResponse.model_validate(_service(request).get_source_or_404(model_id))


@router.post("/models/{model_id}/trace", response_model=TraceRun, status_code=201)
async def run_model_trace(
    model_id: str,
    request: Request,
    payload: TraceRequest | None = None,
) -> TraceRun:
    mode = payload.mode if payload else "inference"
    return await run_in_threadpool(_service(request).run_forward_trace, model_id, mode)


@router.get("/models/{model_id}/traces", response_model=TraceListResponse)
async def list_model_traces(model_id: str, request: Request) -> TraceListResponse:
    items = _service(request).list_traces(model_id)
    return TraceListResponse(items=items, total=len(items))


@router.get("/models/{model_id}/traces/{trace_id}", response_model=TraceRun)
async def get_model_trace(model_id: str, trace_id: str, request: Request) -> TraceRun:
    return _service(request).get_trace_or_404(model_id, trace_id)


@router.delete("/models/{model_id}", status_code=204)
async def delete_model(model_id: str, request: Request) -> Response:
    _service(request).delete_model(model_id)
    return Response(status_code=204)
