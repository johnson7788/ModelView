export interface TraceTensorStats {
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  abs_mean: number | null;
  sample: number[];
}

export interface TraceTensor {
  tensor_ref: string;
  name: string | null;
  dtype: string;
  shape: number[] | null;
  numel: number | null;
  requires_grad: boolean | null;
  stats: TraceTensorStats | null;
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
  attention: TraceAttention[];
  parameter_summary: TraceParameterSummary | null;
  flops_estimate: FlopEstimate | null;
}

export interface TraceListResponse {
  items: TraceSummary[];
  total: number;
}

export interface TraceAttentionHead {
  head_index: number;
  values: number[][];
}

export interface TraceAttention {
  event_id: string;
  node_id: string | null;
  module_path: string;
  module_class: string;
  call_index: number;
  num_heads: number;
  query_length: number;
  key_length: number;
  sample_index: number;
  heads: TraceAttentionHead[];
}

export interface TraceParameterSummary {
  total: number;
  trainable: number;
  frozen: number;
  unique_tensors: number;
  shared_aliases: number;
}

export interface FlopLayerEstimate {
  event_id: string;
  node_id: string | null;
  module_path: string;
  module_class: string;
  call_index: number;
  flops: number;
  formula: string;
}

export interface FlopEstimate {
  method: string;
  input_source: string;
  input_shapes: Array<number[] | null>;
  estimated_flops: number;
  estimated_macs: number;
  covered_events: number;
  uncovered_fx_ops: string[];
  uncovered_containers: string[];
  unsupported_leaves: string[];
  notes: string;
  layers: FlopLayerEstimate[];
}
