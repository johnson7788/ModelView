import type {
  ExampleListResponse,
  ModelIR,
  ModelListResponse,
  ModelRecord,
  SourceFile,
} from '../types/model';
import type { TraceListResponse, TraceRun } from '../types/trace';

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? '';

export class ApiClientError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(message: string, code: string, status: number) {
    super(message);
    this.name = 'ApiClientError';
    this.code = code;
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiClientError('无法连接后端服务，请确认服务已经启动。', 'NETWORK_ERROR', 0);
  }
  if (!response.ok) {
    interface ErrorResponse {
      error?: { code?: string; message?: string };
    }
    let body: ErrorResponse | null = null;
    try {
      body = (await response.json()) as ErrorResponse;
    } catch {
      // The fallback message below is used for non-JSON failures.
    }
    throw new ApiClientError(
      body?.error?.message ?? `请求失败（HTTP ${response.status}）。`,
      body?.error?.code ?? 'HTTP_ERROR',
      response.status,
    );
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function listModels(): Promise<ModelListResponse> {
  return request<ModelListResponse>('/api/models');
}

export function listExamples(): Promise<ExampleListResponse> {
  return request<ExampleListResponse>('/api/examples');
}

export function importExample(slug: string): Promise<ModelRecord> {
  return request<ModelRecord>(`/api/examples/${encodeURIComponent(slug)}/import`, {
    method: 'POST',
  });
}

export function getModel(modelId: string): Promise<ModelRecord> {
  return request<ModelRecord>(`/api/models/${encodeURIComponent(modelId)}`);
}

export function getModelIR(modelId: string): Promise<ModelIR> {
  return request<ModelIR>(`/api/models/${encodeURIComponent(modelId)}/ir`);
}

export async function uploadModel(file: File, name: string, version: string): Promise<ModelRecord> {
  const body = new FormData();
  body.append('file', file, file.name);
  if (name.trim()) body.append('name', name.trim());
  if (version.trim()) body.append('version', version.trim());
  return request<ModelRecord>('/api/models', { method: 'POST', body });
}

export async function uploadPytorchModel(
  code: File,
  name: string,
  version: string,
  config: File | null,
  weights: File | null,
): Promise<ModelRecord> {
  const body = new FormData();
  body.append('code', code, code.name);
  if (config) body.append('config', config, config.name);
  if (weights) body.append('weights', weights, weights.name);
  if (name.trim()) body.append('name', name.trim());
  if (version.trim()) body.append('version', version.trim());
  return request<ModelRecord>('/api/models/pytorch', { method: 'POST', body });
}

export function importHubArchitecture(
  reference: string,
  provider: 'auto' | 'huggingface' | 'modelscope' = 'auto',
): Promise<ModelRecord> {
  return request<ModelRecord>('/api/architecture/import', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reference, provider }),
  });
}

export function getModelSource(modelId: string): Promise<{ files: SourceFile[] }> {
  return request<{ files: SourceFile[] }>(`/api/models/${encodeURIComponent(modelId)}/source`);
}

export function runModelTrace(modelId: string, mode: 'inference' = 'inference'): Promise<TraceRun> {
  return request<TraceRun>(`/api/models/${encodeURIComponent(modelId)}/trace`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode }),
  });
}

export function listModelTraces(modelId: string): Promise<TraceListResponse> {
  return request<TraceListResponse>(`/api/models/${encodeURIComponent(modelId)}/traces`);
}

export function getModelTrace(modelId: string, traceId: string): Promise<TraceRun> {
  return request<TraceRun>(
    `/api/models/${encodeURIComponent(modelId)}/traces/${encodeURIComponent(traceId)}`,
  );
}

export function parseModel(modelId: string): Promise<ModelRecord> {
  return request<ModelRecord>(`/api/models/${encodeURIComponent(modelId)}/parse`, {
    method: 'POST',
  });
}

export function deleteModel(modelId: string): Promise<void> {
  return request<void>(`/api/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' });
}

export function toErrorMessage(error: unknown): string {
  if (error instanceof ApiClientError) return error.message;
  if (error instanceof Error) return error.message;
  return '发生未知错误，请重试。';
}
