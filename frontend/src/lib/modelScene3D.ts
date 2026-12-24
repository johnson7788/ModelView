import { buildVisibleEdges, getVisibleNodeIds, indexNodes, type NodeIndex } from './graph';
import { nodeOrderMap, orderedTopLevelNodes } from './modelInsight';
import type { ModelIR, ModelNode } from '../types/model';

export type SceneVec3 = [number, number, number];

export interface SceneBoxSize {
  width: number;
  height: number;
  depth: number;
}

export interface SceneBounds {
  center: SceneVec3;
  span: SceneVec3;
  radius: number;
}

export interface SceneNodePlacement {
  node: ModelNode;
  position: SceneVec3;
  size: SceneBoxSize;
  rootId: string;
  layer: number;
}

export interface SceneEdgePlacement {
  id: string;
  source: string;
  target: string;
  tensors: string[];
}

export interface SceneRootPlacement {
  id: string;
  name: string;
  nodeCount: number;
  z: number;
}

export interface ModelSceneLayout {
  nodes: SceneNodePlacement[];
  edges: SceneEdgePlacement[];
  roots: SceneRootPlacement[];
  layerCount: number;
  layerSpacing: number;
  bounds: SceneBounds;
}

export interface SceneLayoutOptions {
  layerSpacing?: number;
  hiddenRootIds?: ReadonlySet<string> | readonly string[];
}

export const DEFAULT_LAYER_SPACING = 5.2;
export const MIN_LAYER_SPACING = 3;
export const MAX_LAYER_SPACING = 9;

const LANE_GAP = 4.25;
const SAME_LAYER_GAP = 2.15;

const SIZE_BY_KIND: Record<ModelNode['kind'], SceneBoxSize> = {
  module: { width: 4.1, height: 1.8, depth: 1.3 },
  op: { width: 2.85, height: 1.22, depth: 0.86 },
  io: { width: 2.35, height: 1.42, depth: 1.0 },
};

export function sceneNodeSize(node: ModelNode): SceneBoxSize {
  return SIZE_BY_KIND[node.kind] ?? SIZE_BY_KIND.op;
}

function rootOf(node: ModelNode, byId: NodeIndex): ModelNode {
  let current = node;
  while (current.parent_id) {
    const parent = byId.get(current.parent_id);
    if (!parent) break;
    current = parent;
  }
  return current;
}

function computeRanks(
  nodes: ModelNode[],
  edges: SceneEdgePlacement[],
  order: Map<string, number>,
  byId: NodeIndex,
): Map<string, number> {
  if (edges.length === 0) {
    // Module-tree-only fallback has no FX edges. Use hierarchy depth for a
    // deterministic tree-like 3D arrangement rather than piling everything up.
    const depths = new Map<string, number>();
    for (const node of nodes) {
      let depth = 0;
      let current: ModelNode | undefined = node;
      while (current.parent_id) {
        const parent = byId.get(current.parent_id);
        if (!parent) break;
        depth += 1;
        current = parent;
      }
      depths.set(node.id, depth);
    }
    return depths;
  }

  const outgoing = new Map<string, string[]>();
  const indegree = new Map<string, number>();
  for (const node of nodes) {
    outgoing.set(node.id, []);
    indegree.set(node.id, 0);
  }
  for (const edge of edges) {
    if (edge.source === edge.target) continue;
    outgoing.get(edge.source)?.push(edge.target);
    indegree.set(edge.target, (indegree.get(edge.target) ?? 0) + 1);
  }

  const rank = new Map<string, number>(nodes.map((node) => [node.id, 0]));
  const queue = nodes
    .filter((node) => (indegree.get(node.id) ?? 0) === 0)
    .sort((a, b) => (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0))
    .map((node) => node.id);
  const processed = new Set<string>();
  while (queue.length > 0) {
    const id = queue.shift() as string;
    processed.add(id);
    for (const target of outgoing.get(id) ?? []) {
      rank.set(target, Math.max(rank.get(target) ?? 0, (rank.get(id) ?? 0) + 1));
      const remaining = (indegree.get(target) ?? 0) - 1;
      indegree.set(target, remaining);
      if (remaining === 0) queue.push(target);
    }
  }

  // Malformed/cyclic graphs are outside the static Model IR contract, but the
  // view should still be deterministic. Give leftover nodes the next layers.
  let fallback = Math.max(0, ...rank.values()) + 1;
  for (const node of nodes) {
    if (!processed.has(node.id)) {
      rank.set(node.id, fallback);
      fallback += 1;
    }
  }
  return rank;
}

export function layoutModelScene3D(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  options: SceneLayoutOptions = {},
): ModelSceneLayout {
  const layerSpacing = Math.min(
    MAX_LAYER_SPACING,
    Math.max(MIN_LAYER_SPACING, options.layerSpacing ?? DEFAULT_LAYER_SPACING),
  );
  const byId = indexNodes(ir);
  const order = nodeOrderMap(ir);
  const hidden = new Set(options.hiddenRootIds ?? []);
  const visibleAll = getVisibleNodeIds(ir, expanded, byId);
  const nodes = ir.nodes.filter((node) => {
    if (!visibleAll.has(node.id)) return false;
    return !hidden.has(rootOf(node, byId).id);
  });
  const visibleIds = new Set(nodes.map((node) => node.id));
  const edges: SceneEdgePlacement[] = buildVisibleEdges(ir, expanded, byId)
    .filter((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target))
    .map((edge) => ({
      id: edge.id,
      source: edge.source,
      target: edge.target,
      tensors: edge.tensors,
    }));

  if (nodes.length === 0) {
    return {
      nodes: [],
      edges: [],
      roots: [],
      layerCount: 0,
      layerSpacing,
      bounds: { center: [0, 0, 0], span: [0, 0, 0], radius: 0 },
    };
  }

  const rank = computeRanks(nodes, edges, order, byId);
  const maxRank = Math.max(...rank.values());
  const nodeRoots = new Set(nodes.map((node) => rootOf(node, byId).id));
  const orderedRoots = orderedTopLevelNodes(ir).filter((node) => nodeRoots.has(node.id));
  const roots = orderedRoots.length > 0 ? orderedRoots : [];
  const rootZ = new Map<string, number>();
  roots.forEach((root, index) => {
    rootZ.set(root.id, (index - (roots.length - 1) / 2) * LANE_GAP);
  });

  const cells = new Map<string, ModelNode[]>();
  for (const node of nodes) {
    const cellKey = `${rootOf(node, byId).id}\u0000${rank.get(node.id) ?? 0}`;
    const cell = cells.get(cellKey);
    if (cell) cell.push(node);
    else cells.set(cellKey, [node]);
  }
  const yOffset = new Map<string, number>();
  for (const cell of cells.values()) {
    cell.sort((a, b) => (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0));
    cell.forEach((node, index) => {
      yOffset.set(node.id, (index - (cell.length - 1) / 2) * SAME_LAYER_GAP);
    });
  }

  const placements: SceneNodePlacement[] = nodes.map((node) => {
    const root = rootOf(node, byId);
    const layer = rank.get(node.id) ?? 0;
    return {
      node,
      position: [
        (layer - maxRank / 2) * layerSpacing,
        yOffset.get(node.id) ?? 0,
        rootZ.get(root.id) ?? 0,
      ] as SceneVec3,
      size: sceneNodeSize(node),
      rootId: root.id,
      layer,
    };
  });

  const min: SceneVec3 = [Infinity, Infinity, Infinity];
  const max: SceneVec3 = [-Infinity, -Infinity, -Infinity];
  for (const placement of placements) {
    const { position, size } = placement;
    min[0] = Math.min(min[0], position[0] - size.width / 2);
    max[0] = Math.max(max[0], position[0] + size.width / 2);
    min[1] = Math.min(min[1], position[1] - size.height / 2);
    max[1] = Math.max(max[1], position[1] + size.height / 2);
    min[2] = Math.min(min[2], position[2] - size.depth / 2);
    max[2] = Math.max(max[2], position[2] + size.depth / 2);
  }
  const center: SceneVec3 = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
  const span: SceneVec3 = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
  const rootCounts = new Map<string, number>();
  for (const placement of placements) {
    rootCounts.set(placement.rootId, (rootCounts.get(placement.rootId) ?? 0) + 1);
  }

  return {
    nodes: placements,
    edges,
    roots: roots.map((root) => ({
      id: root.id,
      name: root.name,
      nodeCount: rootCounts.get(root.id) ?? 0,
      z: rootZ.get(root.id) ?? 0,
    })),
    layerCount: maxRank + 1,
    layerSpacing,
    bounds: {
      center,
      span,
      radius: Math.sqrt(span[0] ** 2 + span[1] ** 2 + span[2] ** 2) / 2,
    },
  };
}
