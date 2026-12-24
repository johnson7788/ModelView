import type { ModelEdge, ModelIR, ModelNode, TensorSpec } from '../types/model';
import { indexNodes, visibleRepresentative } from './graph';

export type DiffStatus = 'unchanged' | 'added' | 'removed' | 'modified' | 'uncertain';

export const DIFF_STATUS_COLOR: Record<DiffStatus, string> = {
  unchanged: '',
  added: '#38d9a9',
  removed: '#ff6b86',
  modified: '#ffc35c',
  uncertain: '#b69cff',
};

export interface DiffChange {
  field: string;
  left: string;
  right: string;
}

export interface NodeDiff {
  key: string;
  left: ModelNode | null;
  right: ModelNode | null;
  leftId: string | null;
  rightId: string | null;
  status: DiffStatus;
  matchedBy: 'id' | 'similarity' | 'none';
  similarity: number | null;
  changes: DiffChange[];
}

export interface EdgeDiff {
  key: string;
  left: ModelEdge | null;
  right: ModelEdge | null;
  status: DiffStatus;
  changes: DiffChange[];
}

export interface UncertainPair {
  leftId: string;
  rightId: string;
  leftName: string;
  rightName: string;
  similarity: number;
}

export interface DiffSummary {
  nodes: Record<DiffStatus, number>;
  edges: Record<DiffStatus, number>;
  uncertainPairs: number;
}

export interface ModelDiff {
  nodes: NodeDiff[];
  edges: EdgeDiff[];
  uncertainPairs: UncertainPair[];
  summary: DiffSummary;
  nodeStatusByLeftId: Record<string, DiffStatus>;
  nodeStatusByRightId: Record<string, DiffStatus>;
  edgeStatusByLeftId: Record<string, DiffStatus>;
  edgeStatusByRightId: Record<string, DiffStatus>;
}

export interface DiffOverlay {
  nodeStatus: Record<string, DiffStatus>;
  edgeStatus: Record<string, DiffStatus>;
}

function emptyStatusCounts(): Record<DiffStatus, number> {
  return { unchanged: 0, added: 0, removed: 0, modified: 0, uncertain: 0 };
}

function tensorSignature(tensors: TensorSpec[]): string {
  return tensors
    .map((tensor) => `${tensor.dtype}${tensor.shape ? `[${tensor.shape.join(',')}]` : '[?]'}`)
    .join(' | ');
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const record = value as Record<string, unknown>;
  return `{${Object.keys(record)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${stableStringify(record[key])}`)
    .join(',')}}`;
}

function textChanges(left: ModelNode, right: ModelNode): DiffChange[] {
  const changes: DiffChange[] = [];
  if (left.name !== right.name) {
    changes.push({ field: 'name', left: left.name, right: right.name });
  }
  if (left.op_type !== right.op_type) {
    changes.push({ field: 'op_type', left: left.op_type, right: right.op_type });
  }
  if (left.category !== right.category) {
    changes.push({ field: 'category', left: left.category, right: right.category });
  }
  if (left.kind !== right.kind) {
    changes.push({ field: 'kind', left: left.kind, right: right.kind });
  }
  const leftInputs = tensorSignature(left.inputs);
  const rightInputs = tensorSignature(right.inputs);
  if (leftInputs !== rightInputs) {
    changes.push({ field: 'inputs', left: leftInputs || '—', right: rightInputs || '—' });
  }
  const leftOutputs = tensorSignature(left.outputs);
  const rightOutputs = tensorSignature(right.outputs);
  if (leftOutputs !== rightOutputs) {
    changes.push({ field: 'outputs', left: leftOutputs || '—', right: rightOutputs || '—' });
  }
  const leftParams = left.parameters?.total ?? 0;
  const rightParams = right.parameters?.total ?? 0;
  if (leftParams !== rightParams) {
    changes.push({
      field: 'parameters.total',
      left: String(leftParams),
      right: String(rightParams),
    });
  }
  const leftAttrs = stableStringify(left.attributes);
  const rightAttrs = stableStringify(right.attributes);
  if (leftAttrs !== rightAttrs) {
    changes.push({ field: 'attributes', left: leftAttrs, right: rightAttrs });
  }
  return changes;
}

function nameSimilarity(leftName: string, rightName: string): number {
  const left = leftName.toLowerCase();
  const right = rightName.toLowerCase();
  if (left === right) return 1;
  const leftTokens = new Set(left.split(/[^a-z0-9]+/).filter(Boolean));
  const rightTokens = new Set(right.split(/[^a-z0-9]+/).filter(Boolean));
  let shared = 0;
  for (const token of leftTokens) {
    if (rightTokens.has(token)) shared += 1;
  }
  const union = leftTokens.size + rightTokens.size - shared;
  const tokenScore = union === 0 ? 0 : shared / union;
  // Small tail-token match catches names whose parent path changed.
  const leftTail = Array.from(leftTokens).at(-1) ?? '';
  const rightTail = Array.from(rightTokens).at(-1) ?? '';
  const tailScore = leftTail === rightTail && leftTail.length > 2 ? 0.5 : 0;
  return Math.min(1, Math.max(tokenScore, tailScore));
}

function nodeSimilarity(
  left: ModelNode,
  right: ModelNode,
  pairs: Map<string, string>,
): { score: number; name: number } {
  if (left.kind !== right.kind) return { score: 0, name: 0 };
  let score = 0.12;
  const name = nameSimilarity(left.name, right.name);
  if (left.op_type.toLowerCase() === right.op_type.toLowerCase()) score += 0.2;
  if (left.category === right.category) score += 0.12;
  if (tensorSignature(left.inputs) === tensorSignature(right.inputs)) score += 0.2;
  if (tensorSignature(left.outputs) === tensorSignature(right.outputs)) score += 0.2;
  if ((left.parameters?.total ?? 0) === (right.parameters?.total ?? 0)) score += 0.08;
  const mappedParent = left.parent_id ? pairs.get(left.parent_id) : null;
  const parentsMatch = mappedParent
    ? mappedParent === right.parent_id
    : left.parent_id === null && right.parent_id === null;
  if (parentsMatch) score += 0.1;
  score += name * 0.18;
  return { score: Math.min(1, score), name };
}

function buildNodeDiff(
  left: ModelNode | null,
  right: ModelNode | null,
  status: DiffStatus,
  matchedBy: NodeDiff['matchedBy'],
  similarity: number | null,
): NodeDiff {
  return {
    key: `${left?.id ?? ''}->${right?.id ?? ''}`,
    left,
    right,
    leftId: left?.id ?? null,
    rightId: right?.id ?? null,
    status,
    matchedBy,
    similarity,
    changes: left && right ? textChanges(left, right) : [],
  };
}

function pairMapForNodes(diffs: NodeDiff[]): Map<string, string> {
  const pairs = new Map<string, string>();
  for (const diff of diffs) {
    if (diff.leftId && diff.rightId) pairs.set(diff.leftId, diff.rightId);
  }
  return pairs;
}

function compareNodes(left: ModelIR, right: ModelIR): NodeDiff[] {
  const rightById = new Map(right.nodes.map((node) => [node.id, node]));
  const leftById = new Map(left.nodes.map((node) => [node.id, node]));
  const doneLeft = new Set<string>();
  const doneRight = new Set<string>();
  const diffs: NodeDiff[] = [];
  const pairs = new Map<string, string>();

  for (const leftNode of left.nodes) {
    const rightNode = rightById.get(leftNode.id);
    if (!rightNode) continue;
    const changes = textChanges(leftNode, rightNode);
    diffs.push(
      buildNodeDiff(leftNode, rightNode, changes.length > 0 ? 'modified' : 'unchanged', 'id', 1),
    );
    doneLeft.add(leftNode.id);
    doneRight.add(rightNode.id);
    pairs.set(leftNode.id, rightNode.id);
  }

  let remainingLeft = [...leftById.values()].filter((node) => !doneLeft.has(node.id));
  let remainingRight = [...rightById.values()].filter((node) => !doneRight.has(node.id));

  while (remainingLeft.length > 0 && remainingRight.length > 0) {
    let best: {
      left: ModelNode;
      right: ModelNode;
      score: number;
      name: number;
      secondLeft: number;
      secondRight: number;
    } | null = null;
    const scoreRows = new Map<string, { score: number; name: number }>();
    for (const leftNode of remainingLeft) {
      for (const rightNode of remainingRight) {
        const score = nodeSimilarity(leftNode, rightNode, pairs);
        scoreRows.set(`${leftNode.id}\0${rightNode.id}`, score);
        if (!best || score.score > best.score) {
          best = {
            left: leftNode,
            right: rightNode,
            score: score.score,
            name: score.name,
            secondLeft: 0,
            secondRight: 0,
          };
        }
      }
    }
    if (!best || best.score < 0.45) break;
    for (const rightNode of remainingRight) {
      if (rightNode.id === best.right.id) continue;
      const score = scoreRows.get(`${best.left.id}\0${rightNode.id}`)?.score ?? 0;
      best.secondLeft = Math.max(best.secondLeft, score);
    }
    for (const leftNode of remainingLeft) {
      if (leftNode.id === best.left.id) continue;
      const score = scoreRows.get(`${leftNode.id}\0${best.right.id}`)?.score ?? 0;
      best.secondRight = Math.max(best.secondRight, score);
    }
    const confident =
      best.score >= 0.8 &&
      best.name >= 0.35 &&
      best.score - best.secondLeft >= 0.06 &&
      best.score - best.secondRight >= 0.06;

    diffs.push(
      buildNodeDiff(
        best.left,
        best.right,
        confident
          ? textChanges(best.left, best.right).length > 0
            ? 'modified'
            : 'unchanged'
          : 'uncertain',
        'similarity',
        Number(best.score.toFixed(3)),
      ),
    );
    pairs.set(best.left.id, best.right.id);
    doneLeft.add(best.left.id);
    doneRight.add(best.right.id);
    remainingLeft = remainingLeft.filter((node) => node.id !== best.left.id);
    remainingRight = remainingRight.filter((node) => node.id !== best.right.id);
  }

  for (const node of remainingLeft) {
    diffs.push(buildNodeDiff(node, null, 'removed', 'none', null));
  }
  for (const node of remainingRight) {
    diffs.push(buildNodeDiff(null, node, 'added', 'none', null));
  }
  return diffs;
}

function edgeChanges(left: ModelEdge, right: ModelEdge): DiffChange[] {
  const changes: DiffChange[] = [];
  if (left.tensor !== right.tensor) {
    changes.push({ field: 'tensor', left: left.tensor, right: right.tensor });
  }
  if (left.source_port !== right.source_port) {
    changes.push({
      field: 'source_port',
      left: String(left.source_port),
      right: String(right.source_port),
    });
  }
  if (left.target_port !== right.target_port) {
    changes.push({
      field: 'target_port',
      left: String(left.target_port),
      right: String(right.target_port),
    });
  }
  return changes;
}

function compareEdges(left: ModelIR, right: ModelIR, nodeDiffs: NodeDiff[]): EdgeDiff[] {
  const leftToRight = pairMapForNodes(nodeDiffs);
  const leftEdges = left.edges.map((edge) => ({
    edge,
    source: leftToRight.get(edge.source) ?? `left:${edge.source}`,
    target: leftToRight.get(edge.target) ?? `left:${edge.target}`,
  }));
  const rightEdges = right.edges.map((edge) => ({
    edge,
    source: edge.source,
    target: edge.target,
  }));
  const signature = (item: { edge: ModelEdge; source: string; target: string }) =>
    `${item.source}→${item.target}|${item.edge.tensor}|${item.edge.source_port}|${item.edge.target_port}`;

  const leftBySignature = new Map<string, (typeof leftEdges)[number]>();
  for (const item of leftEdges) leftBySignature.set(signature(item), item);
  const matchedLeft = new Set<string>();
  const matchedRight = new Set<string>();
  const results: EdgeDiff[] = [];

  for (const rightItem of rightEdges) {
    const leftItem = leftBySignature.get(signature(rightItem));
    if (!leftItem) continue;
    matchedLeft.add(leftItem.edge.id);
    matchedRight.add(rightItem.edge.id);
    results.push({
      key: `${leftItem.edge.id}->${rightItem.edge.id}`,
      left: leftItem.edge,
      right: rightItem.edge,
      status: 'unchanged',
      changes: [],
    });
  }

  const leftRest = leftEdges.filter((item) => !matchedLeft.has(item.edge.id));
  const rightRest = rightEdges.filter((item) => !matchedRight.has(item.edge.id));
  const leftGroups = new Map<string, typeof leftRest>();
  const rightGroups = new Map<string, typeof rightRest>();
  for (const item of leftRest) {
    const key = `${item.source}→${item.target}`;
    leftGroups.set(key, [...(leftGroups.get(key) ?? []), item]);
  }
  for (const item of rightRest) {
    const key = `${item.source}→${item.target}`;
    rightGroups.set(key, [...(rightGroups.get(key) ?? []), item]);
  }

  const endpoints = new Set([...leftGroups.keys(), ...rightGroups.keys()]);
  for (const endpoint of endpoints) {
    const lhs = [...(leftGroups.get(endpoint) ?? [])].sort((a, b) =>
      signature(a).localeCompare(signature(b)),
    );
    const rhs = [...(rightGroups.get(endpoint) ?? [])].sort((a, b) =>
      signature(a).localeCompare(signature(b)),
    );
    const paired = Math.min(lhs.length, rhs.length);
    for (let index = 0; index < paired; index += 1) {
      results.push({
        key: `${lhs[index].edge.id}->${rhs[index].edge.id}`,
        left: lhs[index].edge,
        right: rhs[index].edge,
        status: 'modified',
        changes: edgeChanges(lhs[index].edge, rhs[index].edge),
      });
    }
    for (let index = paired; index < lhs.length; index += 1) {
      results.push({
        key: `left:${lhs[index].edge.id}`,
        left: lhs[index].edge,
        right: null,
        status: 'removed',
        changes: [],
      });
    }
    for (let index = paired; index < rhs.length; index += 1) {
      results.push({
        key: `right:${rhs[index].edge.id}`,
        left: null,
        right: rhs[index].edge,
        status: 'added',
        changes: [],
      });
    }
  }
  return results;
}

export function buildModelDiff(left: ModelIR, right: ModelIR): ModelDiff {
  const nodes = compareNodes(left, right);
  const edges = compareEdges(left, right, nodes);
  const nodeCounts = emptyStatusCounts();
  const edgeCounts = emptyStatusCounts();
  for (const node of nodes) nodeCounts[node.status] += 1;
  for (const edge of edges) edgeCounts[edge.status] += 1;
  const nodeStatusByLeftId: Record<string, DiffStatus> = {};
  const nodeStatusByRightId: Record<string, DiffStatus> = {};
  const edgeStatusByLeftId: Record<string, DiffStatus> = {};
  const edgeStatusByRightId: Record<string, DiffStatus> = {};
  for (const node of nodes) {
    if (node.leftId) nodeStatusByLeftId[node.leftId] = node.status;
    if (node.rightId) nodeStatusByRightId[node.rightId] = node.status;
  }
  for (const edge of edges) {
    if (edge.left) edgeStatusByLeftId[edge.left.id] = edge.status;
    if (edge.right) edgeStatusByRightId[edge.right.id] = edge.status;
  }
  const uncertainPairs = nodes
    .filter((node) => node.status === 'uncertain' && node.left && node.right)
    .map((node) => ({
      leftId: node.leftId as string,
      rightId: node.rightId as string,
      leftName: node.left?.name ?? '',
      rightName: node.right?.name ?? '',
      similarity: node.similarity ?? 0,
    }));
  return {
    nodes,
    edges,
    uncertainPairs,
    summary: {
      nodes: nodeCounts,
      edges: edgeCounts,
      uncertainPairs: uncertainPairs.length,
    },
    nodeStatusByLeftId,
    nodeStatusByRightId,
    edgeStatusByLeftId,
    edgeStatusByRightId,
  };
}

/**
 * Build a right-model view with left-only removed nodes inserted as ghosts,
 * so 2D and 3D viewers can highlight the same full diff set.
 */
export function buildDiffOverlay(
  _left: ModelIR,
  right: ModelIR,
  diff: ModelDiff,
): { ir: ModelIR; overlay: DiffOverlay } {
  const nodes = [...right.nodes];
  const seenNodeIds = new Set(nodes.map((node) => node.id));
  for (const nodeDiff of diff.nodes) {
    if (nodeDiff.left && !nodeDiff.right && !seenNodeIds.has(nodeDiff.left.id)) {
      nodes.push(nodeDiff.left);
      seenNodeIds.add(nodeDiff.left.id);
    }
  }

  const edges = [...right.edges];
  const overlay: DiffOverlay = { nodeStatus: {}, edgeStatus: {} };
  for (const node of right.nodes) {
    overlay.nodeStatus[node.id] = diff.nodeStatusByRightId[node.id] ?? 'unchanged';
  }
  for (const node of nodes) {
    if (!(node.id in overlay.nodeStatus)) {
      overlay.nodeStatus[node.id] = diff.nodeStatusByLeftId[node.id] ?? 'unchanged';
    }
  }
  for (const edge of right.edges) {
    overlay.edgeStatus[edge.id] = diff.edgeStatusByRightId[edge.id] ?? 'unchanged';
  }
  for (const edgeDiff of diff.edges) {
    if (edgeDiff.status !== 'removed' || !edgeDiff.left) continue;
    const id = `diff-left:${edgeDiff.left.id}`;
    edges.push({ ...edgeDiff.left, id });
    overlay.edgeStatus[id] = 'removed';
  }
  return {
    ir: {
      ...right,
      nodes,
      edges,
      summary: {
        ...right.summary,
        node_count: nodes.filter((node) => node.kind === 'op').length,
        module_count: nodes.filter((node) => node.kind === 'module').length,
        edge_count: edges.length,
      },
    },
    overlay,
  };
}

export function nodeStatusLabel(status: DiffStatus): string {
  return {
    unchanged: '相同',
    added: '新增',
    removed: '删除',
    modified: '修改',
    uncertain: '未确定',
  }[status];
}

export function edgeStatusLabel(status: DiffStatus): string {
  return {
    unchanged: '相同',
    added: '新增连接',
    removed: '删除连接',
    modified: '修改连接',
    uncertain: '未确定',
  }[status];
}

/**
 * React Flow and the Three scene show aggregated visible edges whose ids are
 * `ve:<source>→<target>`. The raw diff is keyed by Model IR edge ids, so
 * project the status back onto the same collapsed/expanded visible graph both
 * viewers use.
 */
export function projectVisibleEdgeStatus(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  overlay: DiffOverlay,
): Record<string, DiffStatus> {
  const byId = indexNodes(ir);
  const grouped = new Map<string, Set<DiffStatus>>();
  for (const edge of ir.edges) {
    const source = visibleRepresentative(edge.source, byId, expanded);
    const target = visibleRepresentative(edge.target, byId, expanded);
    if (!source || !target || source === target) continue;
    const id = `ve:${source}→${target}`;
    const group = grouped.get(id) ?? new Set<DiffStatus>();
    group.add(overlay.edgeStatus[edge.id] ?? 'unchanged');
    grouped.set(id, group);
  }
  const result: Record<string, DiffStatus> = {};
  for (const [id, statuses] of grouped) {
    const changed = [...statuses].filter((status) => status !== 'unchanged');
    if (changed.length === 0) result[id] = 'unchanged';
    else if (changed.length === 1) result[id] = changed[0];
    else result[id] = 'modified';
  }
  return result;
}
