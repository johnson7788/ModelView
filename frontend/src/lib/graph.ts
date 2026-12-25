import type { ModelIR, ModelNode } from '../types/model';

export interface VisibleEdge {
  id: string;
  source: string;
  target: string;
  tensors: string[];
}

export type NodeIndex = Map<string, ModelNode>;

export function indexNodes(ir: ModelIR): NodeIndex {
  return new Map(ir.nodes.map((node) => [node.id, node]));
}

export function getAncestorIds(node: ModelNode, byId: NodeIndex): string[] {
  const ancestors: string[] = [];
  let parentId = node.parent_id;
  while (parentId) {
    const parent = byId.get(parentId);
    if (!parent) break;
    ancestors.push(parent.id);
    parentId = parent.parent_id;
  }
  return ancestors;
}

/**
 * A collapsed module replaces its descendants. An expanded module is hidden in
 * favor of its visible children. This single rule powers both levels of nesting
 * and cross-module edge remapping.
 */
export function getVisibleNodeIds(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  byId: NodeIndex = indexNodes(ir),
): Set<string> {
  const visible = new Set<string>();
  for (const node of ir.nodes) {
    const ancestors = getAncestorIds(node, byId);
    if (!ancestors.every((id) => expanded[id] === true)) continue;
    if (node.kind === 'module' && expanded[node.id]) continue;
    visible.add(node.id);
  }
  return visible;
}

export function visibleRepresentative(
  nodeId: string,
  byId: NodeIndex,
  expanded: Record<string, boolean>,
): string | null {
  const node = byId.get(nodeId);
  if (!node) return null;
  // Walk from the outermost module inward. The first collapsed ancestor hides
  // the whole subtree below it, even if a nested module was left expanded.
  const ancestors = getAncestorIds(node, byId).reverse();
  for (const ancestorId of ancestors) {
    if (!expanded[ancestorId]) return ancestorId;
  }
  return node.id;
}

export function buildVisibleEdges(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  byId: NodeIndex = indexNodes(ir),
): VisibleEdge[] {
  const grouped = new Map<string, VisibleEdge>();
  for (const edge of ir.edges) {
    const source = visibleRepresentative(edge.source, byId, expanded);
    const target = visibleRepresentative(edge.target, byId, expanded);
    if (!source || !target || source === target) continue;
    const key = `${source}→${target}`;
    let visibleEdge = grouped.get(key);
    if (!visibleEdge) {
      visibleEdge = { id: `ve:${key}`, source, target, tensors: [] };
      grouped.set(key, visibleEdge);
    }
    if (!visibleEdge.tensors.includes(edge.tensor)) visibleEdge.tensors.push(edge.tensor);
  }
  return [...grouped.values()];
}

export function getExpansionToReveal(
  nodeId: string,
  byId: NodeIndex,
  expanded: Record<string, boolean>,
): Record<string, boolean> {
  const node = byId.get(nodeId);
  if (!node) return { ...expanded };
  const next = { ...expanded };
  if (node.kind === 'module') next[node.id] = false;
  let parentId = node.parent_id;
  while (parentId) {
    next[parentId] = true;
    parentId = byId.get(parentId)?.parent_id ?? null;
  }
  return next;
}

export function searchModelNodes(ir: ModelIR, query: string): ModelNode[] {
  const needle = query.trim().toLowerCase();
  if (!needle) return [];
  const terms = needle.split(/\s+/).filter(Boolean);
  const matches = ir.nodes.filter((node) => {
    const haystack = [node.name, node.op_type, node.category, node.id].join(' ').toLowerCase();
    return terms.every((term) => haystack.includes(term));
  });
  const score = (node: ModelNode): number => {
    const name = node.name.toLowerCase();
    const type = node.op_type.toLowerCase();
    if (name === needle || type === needle) return 0;
    if (name.startsWith(needle) || type.startsWith(needle)) return 1;
    if (name.includes(needle) || type.includes(needle)) return 2;
    return 3;
  };
  return [...matches].sort((a, b) => score(a) - score(b) || a.id.localeCompare(b.id));
}

export function moduleIds(ir: ModelIR): string[] {
  return ir.nodes.filter((node) => node.kind === 'module').map((node) => node.id);
}
