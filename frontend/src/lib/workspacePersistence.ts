import type { ModelIR } from '../types/model';

export type WorkspaceView = '2d' | '3d' | 'trace' | 'analysis';

export interface WorkspaceSnapshot {
  schema_version: 1;
  saved_at: string;
  model: {
    id: string;
    name: string;
    version: string;
    framework: string;
  };
  view: WorkspaceView;
  selected_node_id: string | null;
  layout: {
    expanded_modules: Record<string, boolean>;
  };
}

export interface WorkspaceSnapshotInput {
  view: WorkspaceView;
  selectedNodeId: string | null;
  expandedModules: Record<string, boolean>;
}

export interface WorkspaceRestorePlan {
  ok: boolean;
  error?: string;
  view?: WorkspaceView;
  selectedNodeId?: string | null;
  expandedModules?: Record<string, boolean>;
  droppedExpanded?: number;
}

const STORAGE_PREFIX = 'modelview.workspace.v1:';
const WORKSHEET_VIEWS: WorkspaceView[] = ['2d', '3d', 'trace', 'analysis'];

export function workspaceStorageKey(modelId: string): string {
  return `${STORAGE_PREFIX}${modelId}`;
}

export function isWorkspaceView(value: unknown): value is WorkspaceView {
  return typeof value === 'string' && WORKSHEET_VIEWS.includes(value as WorkspaceView);
}

export function createWorkspaceSnapshot(
  ir: ModelIR,
  input: WorkspaceSnapshotInput,
  now: Date = new Date(),
): WorkspaceSnapshot {
  const moduleIds = new Set(
    ir.nodes.filter((node) => node.kind === 'module').map((node) => node.id),
  );
  const validNodeIds = new Set(ir.nodes.map((node) => node.id));
  const expandedModules = Object.fromEntries(
    Object.entries(input.expandedModules).filter(
      ([nodeId, expanded]) => expanded === true && moduleIds.has(nodeId),
    ),
  );
  return {
    schema_version: 1,
    saved_at: now.toISOString(),
    model: {
      id: ir.model_id,
      name: ir.name,
      version: ir.version,
      framework: ir.framework,
    },
    view: input.view,
    selected_node_id:
      input.selectedNodeId && validNodeIds.has(input.selectedNodeId) ? input.selectedNodeId : null,
    layout: { expanded_modules: expandedModules },
  };
}

export function saveWorkspaceSnapshot(
  ir: ModelIR,
  input: WorkspaceSnapshotInput,
): WorkspaceSnapshot | null {
  if (typeof window === 'undefined') return null;
  const snapshot = createWorkspaceSnapshot(ir, input);
  try {
    window.localStorage.setItem(workspaceStorageKey(ir.model_id), JSON.stringify(snapshot));
    return snapshot;
  } catch {
    return null;
  }
}

export function loadWorkspaceSnapshot(modelId: string): WorkspaceSnapshot | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(workspaceStorageKey(modelId));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as WorkspaceSnapshot;
    if (
      !parsed ||
      parsed.schema_version !== 1 ||
      !parsed.model ||
      !isWorkspaceView(parsed.view) ||
      !parsed.layout ||
      typeof parsed.layout.expanded_modules !== 'object'
    ) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function clearWorkspaceSnapshot(modelId: string): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.removeItem(workspaceStorageKey(modelId));
  } catch {
    // Storage can be unavailable in private mode; the UI remains usable.
  }
}

export function planWorkspaceRestore(
  snapshot: WorkspaceSnapshot,
  ir: ModelIR,
): WorkspaceRestorePlan {
  if (snapshot.model.id !== ir.model_id || snapshot.model.version !== ir.version) {
    return {
      ok: false,
      error: `快照是 ${snapshot.model.name} ${snapshot.model.version}，当前为 ${ir.name} ${ir.version}`,
    };
  }
  if (!isWorkspaceView(snapshot.view)) return { ok: false, error: '快照视图类型无效' };
  if (snapshot.view === 'trace' && ir.framework !== 'pytorch') {
    return { ok: false, error: '此快照保存了真实的动态演示视图，但当前模型不支持 Trace' };
  }
  const validNodeIds = new Set(ir.nodes.map((node) => node.id));
  const moduleIds = new Set(
    ir.nodes.filter((node) => node.kind === 'module').map((node) => node.id),
  );
  const expandedModules: Record<string, boolean> = {};
  let droppedExpanded = 0;
  for (const [nodeId, value] of Object.entries(snapshot.layout.expanded_modules ?? {})) {
    if (value === true && moduleIds.has(nodeId)) expandedModules[nodeId] = true;
    else droppedExpanded += 1;
  }
  const selectedNodeId =
    snapshot.selected_node_id && validNodeIds.has(snapshot.selected_node_id)
      ? snapshot.selected_node_id
      : null;
  return {
    ok: true,
    view: snapshot.view,
    selectedNodeId,
    expandedModules,
    droppedExpanded,
  };
}
