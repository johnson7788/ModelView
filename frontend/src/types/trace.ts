export interface TraceTensor {
  tensor_ref: string;
  name: string | null;
  dtype: string;
  shape: number[] | null;
  numel: number | null;
  requires_grad: boolean | null;
}

export interface TraceEvent {
  event_id: string;
  sequence: number;
  node_id: string | null;
  module_path: string;
  module_class: string;
  call_index: number;
  call_key: string;
  parent_event_id: string | null;
  inputs: TraceTensor[];
  outputs: TraceTensor[];
  start_ms: number;
  duration_ms: number | null;
  is_leaf: boolean;
}

export interface TraceSummary {
  schema_version: number;
  id: string;
  model_id: string;
  model_name: string;
  model_version: string;
  format: string;
  mode: 'inference';
  input_source: 'example_inputs';
  status: 'completed' | 'failed';
  created_at: string;
  duration_ms: number;
  event_count: number;
  error: string | null;
}

export interface TraceRun extends TraceSummary {
  inputs: TraceTensor[];
  outputs: TraceTensor[];
  events: TraceEvent[];
  warnings: Array<{ code: string; message: string }>;
}

export interface TraceListResponse {
  items: TraceSummary[];
  total: number;
}
