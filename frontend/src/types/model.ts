export type ShapeDim = number | string | null;
export type ShapeSource = 'declared' | 'inferred' | 'unknown';
export type TensorRole = 'activation' | 'input' | 'output' | 'parameter';
export type NodeKind = 'op' | 'module' | 'io';

export interface TensorSpec {
  name: string;
  dtype: string;
  shape: ShapeDim[] | null;
  shape_source: ShapeSource;
  role: TensorRole;
}

export interface NodeParameters {
  total: number;
  trainable: number | null;
  weight_names: string[];
}

export interface ModelNode {
  id: string;
  name: string;
  op_type: string;
  category: string;
  kind: NodeKind;
  parent_id: string | null;
  children: string[];
  inputs: TensorSpec[];
  outputs: TensorSpec[];
  attributes: Record<string, unknown>;
  parameters: NodeParameters | null;
  io_role: 'input' | 'output' | null;
  source?: Record<string, unknown> | null;
  layout?: Record<string, unknown> | null;
  metadata: Record<string, unknown>;
}

export interface ModelEdge {
  id: string;
  source: string;
  target: string;
  tensor: string;
  source_port: number;
  target_port: number;
}

export interface ParameterInfo {
  name: string;
  dtype: string;
  shape: number[];
  count: number;
  consumers: string[];
}

export interface ModelSummary {
  node_count: number;
  module_count: number;
  edge_count: number;
  parameter_count: number;
  total_parameters: number;
  input_count: number;
  output_count: number;
}

export interface ModelIRMetadata {
  parser?: string;
  ir_version?: number;
  opset?: number | null;
  producer?: string | null;
  warnings?: Array<{ code: string; message: string; node_id?: string }>;
  module_inference?: string;
  architecture_source?: string;
  weights_loaded?: boolean;
  architecture_import?: ArchitectureImportInfo;
  [key: string]: unknown;
}

export interface ArchitectureParameterEstimate {
  total: number;
  active: number;
  breakdown: Record<string, number>;
  dense_layers?: number;
  moe_layers?: number;
}

export interface ArchitectureImportInfo {
  source_kind: 'config_derived';
  provider: 'huggingface' | 'modelscope';
  repo_id: string;
  revision: string;
  source_url: string;
  resolved_endpoint: string;
  config_url: string;
  family: string;
  architectures: string[];
  model_type: string;
  layer_count: number;
  hidden_size: number;
  attention_heads: number;
  kv_heads: number;
  head_dim: number;
  vocab_size: number;
  intermediate_size: number | null;
  moe_intermediate_size: number | null;
  expert_count: number | null;
  active_experts: number | null;
  shared_experts: number | null;
  attention_type: string;
  vision: {
    layer_count: number;
    hidden_size: number;
    attention_heads: number;
    intermediate_size: number;
    patch_size: number;
    downsample_ratio: number;
  } | null;
  quantization: Record<string, string> | null;
  features: string[];
  parameter_estimate: ArchitectureParameterEstimate;
  weights: { file_count: number | null; bytes: number | null; downloaded: boolean };
  index: {
    filename: string;
    bytes: number;
    tensor_count: number;
    shard_count: number;
    total_size: number | null;
  } | null;
  downloaded_files: string[];
  code_candidates: string[];
  notes: string[];
}

export interface ModelIR {
  schema_version: string;
  model_id: string;
  name: string;
  framework: string;
  format: string;
  version: string;
  nodes: ModelNode[];
  edges: ModelEdge[];
  inputs: TensorSpec[];
  outputs: TensorSpec[];
  parameters: ParameterInfo[];
  summary: ModelSummary;
  execution?: Record<string, unknown> | null;
  metadata: ModelIRMetadata;
}

export type ParseStatus = 'uploaded' | 'parsing' | 'parsed' | 'failed';

export interface ParseError {
  code: string;
  message: string;
}

export type ModelArtifactRole = 'model' | 'code' | 'config' | 'weights' | 'index';

export interface ModelArtifact {
  role: ModelArtifactRole;
  filename: string;
  size: number;
}

export interface ModelRecord {
  id: string;
  name: string;
  version: string;
  format: string;
  original_filename: string;
  file_size: number;
  sha256: string;
  created_at: string;
  updated_at: string;
  parse_status: ParseStatus;
  parse_error: ParseError | null;
  summary: ModelSummary | null;
  artifacts?: ModelArtifact[];
}

export interface ModelListResponse {
  items: ModelRecord[];
  total: number;
}

export interface ExampleSummary {
  slug: string;
  name: string;
  version: string;
  format: string;
  description: string;
  highlights: string[];
  summary: ModelSummary;
  trace_supported: boolean;
  imported_model_id: string | null;
  imported_parse_status: ParseStatus | null;
}

export interface ExampleListResponse {
  items: ExampleSummary[];
  total: number;
}

export interface SourceFile {
  path: string;
  language: string;
  content: string;
}
