import { buildVisibleEdges, getVisibleNodeIds, indexNodes, type NodeIndex } from './graph';
import { formatShape } from './format';
import { nodeOrderMap, orderedChildren, orderedTopLevelNodes } from './modelInsight';
import type { ModelIR, ModelNode, ShapeDim } from '../types/model';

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
  depth: number;
  /** Architecture stage blocks: every top-level root grouped into this block. */
  stageRootIds?: string[];
  stageLabel?: string;
  stageDetail?: string;
  stageKind?: 'input' | 'embedding' | 'block' | 'head' | 'output' | 'module' | 'other';
  stageStackCount?: number;
  branchLabel?: string;
  branchColor?: string;
  stageNodeCount?: number;
  stageParamTotal?: number;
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

export interface SceneStagePlacement {
  id: string;
  label: string;
  rootIds: string[];
  center: SceneVec3;
  span: SceneVec3;
}

export interface SceneFocusInfo {
  id: string;
  name: string;
  opType: string;
  childCount: number;
}

export interface ModelSceneLayout {
  nodes: SceneNodePlacement[];
  edges: SceneEdgePlacement[];
  roots: SceneRootPlacement[];
  stages: SceneStagePlacement[];
  layerCount: number;
  depthCount: number;
  layerSpacing: number;
  bounds: SceneBounds;
  focus?: SceneFocusInfo;
  branchPointCount?: number;
  branchLaneCount?: number;
  visibleTensorCount?: number;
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
const DEPTH_GAP = 4.2;

const SIZE_BY_KIND: Record<ModelNode['kind'], SceneBoxSize> = {
  module: { width: 4.1, height: 1.8, depth: 1.3 },
  op: { width: 2.85, height: 1.22, depth: 0.86 },
  io: { width: 2.35, height: 1.42, depth: 1.0 },
};

export function sceneNodeSize(node: ModelNode): SceneBoxSize {
  const base = SIZE_BY_KIND[node.kind] ?? SIZE_BY_KIND.op;
  const parameters = node.parameters?.total ?? 0;
  // A logarithmic size cue makes parameter-heavy projections visibly bigger
  // without letting a single huge tensor crush the rest of the scene.
  const scale = 1 + Math.min(0.75, Math.log10(parameters + 1) * 0.1);
  return {
    width: base.width * scale,
    height: base.height * scale,
    depth: base.depth * scale,
  };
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

function hierarchyDepth(node: ModelNode, byId: NodeIndex): number {
  let depth = 0;
  let current: ModelNode | undefined = node;
  while (current?.parent_id) {
    current = byId.get(current.parent_id);
    if (current) depth += 1;
  }
  return depth;
}

function measureBounds(placements: SceneNodePlacement[]): SceneBounds {
  if (placements.length === 0) {
    return { center: [0, 0, 0], span: [0, 0, 0], radius: 0 };
  }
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
  return {
    center,
    span,
    radius: Math.sqrt(span[0] ** 2 + span[1] ** 2 + span[2] ** 2) / 2,
  };
}

function stageName(root: ModelNode): string {
  return root.name.replace(/\s+\d+$/, '').trim();
}

function buildStages(roots: ModelNode[], placements: SceneNodePlacement[]): SceneStagePlacement[] {
  interface Group {
    ids: string[];
    label: string;
    opType: string;
  }
  const groups: Group[] = [];
  for (const root of roots) {
    const previous = groups.at(-1);
    if (
      previous &&
      root.kind === 'module' &&
      previous.opType === root.op_type &&
      previous.label === stageName(root)
    ) {
      previous.ids.push(root.id);
    } else {
      groups.push({ ids: [root.id], label: stageName(root), opType: root.op_type });
    }
  }
  return groups.map((group) => {
    const rootIds = new Set(group.ids);
    const groupPlacements = placements.filter((placement) => rootIds.has(placement.rootId));
    const bounds = measureBounds(groupPlacements);
    return {
      id: `stage:${group.ids[0]}`,
      label: group.ids.length > 1 ? `${group.label} ×${group.ids.length}` : group.label,
      rootIds: group.ids,
      center: bounds.center,
      span: bounds.span,
    };
  });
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
      stages: [],
      layerCount: 0,
      depthCount: 0,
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
  const depthOf = new Map(nodes.map((node) => [node.id, hierarchyDepth(node, byId)]));

  const placements: SceneNodePlacement[] = nodes.map((node) => {
    const root = rootOf(node, byId);
    const layer = rank.get(node.id) ?? 0;
    const depth = depthOf.get(node.id) ?? 0;
    return {
      node,
      position: [
        (layer - maxRank / 2) * layerSpacing,
        -(depth * DEPTH_GAP) + (yOffset.get(node.id) ?? 0),
        rootZ.get(root.id) ?? 0,
      ] as SceneVec3,
      size: sceneNodeSize(node),
      rootId: root.id,
      layer,
      depth,
    };
  });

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
    stages: buildStages(roots, placements),
    layerCount: maxRank + 1,
    depthCount: Math.max(0, ...depthOf.values()) + 1,
    layerSpacing,
    bounds: measureBounds(placements),
  };
}

function shapeDimensionValue(dim: ShapeDim | undefined, fallback: number): number {
  if (typeof dim === 'number' && Number.isFinite(dim) && dim > 0) return dim;
  if (typeof dim === 'string') {
    const lower = dim.toLowerCase();
    if (lower.includes('batch')) return 2;
    if (lower.includes('head')) return 4;
    if (lower.includes('seq') || lower.includes('token') || lower.includes('len')) return 8;
    if (lower.includes('hidden') || lower.includes('model') || lower.includes('embed')) return 48;
    if (lower.includes('class') || lower.includes('vocab')) return 32;
  }
  return fallback;
}

/**
 * Turn an output tensor shape into a readable 3D block. X / width follows the
 * sequence dim, Y / height the feature dim and Z / depth the batch dim; all
 * dimensions use log scaling so a 3072-wide feature stays inspectable.
 */
export function tensorBoxSize(node: ModelNode): SceneBoxSize {
  const tensor =
    node.outputs.find((item) => item.role !== 'parameter') ??
    node.outputs[0] ??
    node.inputs.find((item) => item.role !== 'parameter') ??
    node.inputs[0];
  const shape = tensor?.shape;
  if (!shape || shape.length === 0) {
    return sceneNodeSize(node);
  }
  const tail = shape.slice(-3);
  let depthDim: number;
  let widthDim: number;
  let heightDim: number;
  if (tail.length >= 3) {
    depthDim = shapeDimensionValue(tail[0], 1);
    widthDim = shapeDimensionValue(tail[1], 1);
    heightDim = shapeDimensionValue(tail[2], 1);
  } else if (tail.length === 2) {
    depthDim = shapeDimensionValue(tail[0], 1);
    widthDim = shapeDimensionValue(tail[1], 1);
    heightDim = 1;
  } else {
    depthDim = 1;
    widthDim = shapeDimensionValue(tail[0], 1);
    heightDim = 1;
  }
  return {
    width: Math.min(3.9, Math.max(1.5, 1.6 + Math.log2(widthDim) * 0.42)),
    height: Math.min(4.2, Math.max(1.05, 1.05 + Math.log2(heightDim) * 0.48)),
    depth: Math.min(2.7, Math.max(0.85, 0.8 + Math.log2(depthDim) * 0.55)),
  };
}

export function layoutTensorScene3D(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  options: SceneLayoutOptions = {},
): ModelSceneLayout {
  const base = layoutModelScene3D(ir, expanded, options);
  if (base.nodes.length === 0) return base;
  const byId = indexNodes(ir);
  const nodes = base.nodes.map((placement) => ({
    ...placement,
    size: tensorBoxSize(placement.node),
  }));
  const rootNodes = base.roots
    .map((root) => byId.get(root.id))
    .filter((node): node is ModelNode => Boolean(node));
  return {
    ...base,
    nodes,
    stages: buildStages(rootNodes, nodes),
    bounds: measureBounds(nodes),
    visibleTensorCount: nodes.filter((placement) =>
      placement.node.outputs.some((tensor) => tensor.shape !== null),
    ).length,
  };
}

/** Tensor mode focuses one selected node so the data volume is the hero. */
export function layoutTensorFocusScene(
  ir: ModelIR,
  nodeId: string | null,
  options: SceneLayoutOptions = {},
): ModelSceneLayout | null {
  if (!nodeId) return null;
  const byId = indexNodes(ir);
  const node = byId.get(nodeId);
  if (!node) return null;
  const base = tensorBoxSize(node);
  const size: SceneBoxSize = {
    width: base.width * 1.45,
    height: base.height * 1.45,
    depth: base.depth * 1.45,
  };
  const placement: SceneNodePlacement = {
    node,
    position: [0, 0, 0],
    size,
    rootId: node.id,
    layer: 0,
    depth: 0,
  };
  return {
    nodes: [placement],
    edges: [],
    roots: [],
    stages: [],
    layerCount: 1,
    depthCount: 1,
    layerSpacing: options.layerSpacing ?? DEFAULT_LAYER_SPACING,
    bounds: measureBounds([placement]),
    visibleTensorCount: 1,
  };
}

/**
 * Pick the nearest selected module with children to explode; fall back to the
 * first explodable module in the model for an unselected / operator selection.
 */
export function explodableModuleFor(ir: ModelIR, nodeId: string | null): ModelNode | null {
  const byId = indexNodes(ir);
  let current = nodeId ? byId.get(nodeId) : undefined;
  while (current) {
    if (current.kind === 'module' && current.children.length > 0) return current;
    current = current.parent_id ? byId.get(current.parent_id) : undefined;
  }
  return ir.nodes.find((node) => node.kind === 'module' && node.children.length > 0) ?? null;
}

/**
 * Exploded-module mode: only direct children of the focus module are shown,
 * arranged on radial 3D rings (execution order walks around the rings).
 */
export function layoutExplodedModule(
  ir: ModelIR,
  moduleId: string | null,
  options: SceneLayoutOptions = {},
): ModelSceneLayout | null {
  if (!moduleId) return null;
  const byId = indexNodes(ir);
  const moduleNode = byId.get(moduleId);
  if (!moduleNode || moduleNode.kind !== 'module') return null;
  const children = orderedChildren(ir, moduleNode);
  if (children.length === 0) return null;

  const childIds = new Set(children.map((node) => node.id));
  const expanded: Record<string, boolean> = {};
  for (
    let n: ModelNode | undefined = moduleNode;
    n;
    n = n.parent_id ? byId.get(n.parent_id) : undefined
  )
    expanded[n.id] = true;
  const edges = buildVisibleEdges(ir, expanded, byId).filter(
    (e) => childIds.has(e.source) && childIds.has(e.target),
  );
  const order = nodeOrderMap(ir);
  const rank = computeRanks(children, edges, order, byId);
  const maxRank = Math.max(...rank.values());
  const ordered = [...children].sort(
    (left, right) =>
      (rank.get(left.id) ?? 0) - (rank.get(right.id) ?? 0) ||
      (order.get(left.id) ?? 0) - (order.get(right.id) ?? 0) ||
      left.id.localeCompare(right.id),
  );
  const layerSpacing = options.layerSpacing ?? DEFAULT_LAYER_SPACING;
  const columnGap = 2.8 + layerSpacing * 0.45;
  const columns = new Map<number, ModelNode[]>();
  for (const node of ordered) {
    const layer = rank.get(node.id) ?? 0;
    const column = columns.get(layer);
    if (column) column.push(node);
    else columns.set(layer, [node]);
  }
  const placements: SceneNodePlacement[] = [];
  for (const column of columns.values()) {
    column.forEach((node, index) => {
      const layer = rank.get(node.id) ?? 0;
      placements.push({
        node,
        position: [
          (layer - maxRank / 2) * columnGap,
          ((column.length - 1) / 2 - index) * 3.1,
          0,
        ] as SceneVec3,
        size: { width: 3.35, height: 1.45, depth: 0.65 },
        rootId: moduleNode.id,
        layer,
        depth: Math.max(1, hierarchyDepth(node, byId) - hierarchyDepth(moduleNode, byId)),
      });
    });
  }
  const depthCount = Math.max(1, ...placements.map((placement) => placement.depth)) + 1;
  return {
    nodes: placements,
    edges,
    roots: [],
    stages: [],
    layerCount: maxRank + 1,
    depthCount,
    layerSpacing,
    bounds: measureBounds(placements),
    focus: {
      id: moduleNode.id,
      name: moduleNode.name,
      opType: moduleNode.op_type,
      childCount: children.length,
    },
  };
}

/**
 * Branch-network mode: every fork spreads its successors across the Z lane
 * axis, a single-path node inherits its source lane, and merges average the
 * incoming lanes. X remains execution rank, so forks read as a 3D fan.
 */
export function layoutBranchScene3D(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  options: SceneLayoutOptions = {},
): ModelSceneLayout {
  // Project one explicit MoE container to its routing semantics. Routing
  // arrows denote gate contributions, not observed expert activation.
  const blocks = ir.nodes.filter((n) => n.op_type === 'SparseMoEBlock');
  const block = blocks[0];
  if (blocks.length === 1 && block && !new Set(options.hiddenRootIds).size) {
    const byId = indexNodes(ir);
    const children = orderedChildren(ir, block);
    const router = children.find((n) => n.op_type === 'TopKRouter');
    const list = children.find((n) => n.op_type === 'ModuleList');
    const experts = list ? orderedChildren(ir, list).filter((n) => n.op_type === 'Expert') : [];
    const merge = children.filter((n) => n.op_type.toLowerCase() === 'add').at(-1);
    const output = ir.nodes.filter((n) => n.io_role === 'output');
    if (router && merge && experts.length >= 2 && experts.length <= 8 && output.length === 1) {
      const spacing = options.layerSpacing ?? DEFAULT_LAYER_SPACING;
      const nodes: SceneNodePlacement[] = [];
      const edges: SceneEdgePlacement[] = [];
      function box(
        node: ModelNode,
        label: string,
        x: number,
        y: number,
        layer: number,
        color: string,
      ) {
        nodes.push({
          node,
          position: [x, y, 0],
          layer,
          depth: hierarchyDepth(node, byId),
          rootId: rootOf(node, byId).id,
          size: { width: layer === 1 ? 3.55 : 4.2, height: layer === 1 ? 1.85 : 1.16, depth: 0.96 },
          branchLabel: label,
          branchColor: color,
        });
      }
      function join(a: ModelNode, b: ModelNode) {
        edges.push({ source: a.id, target: b.id, id: `route:${a.id}→${b.id}`, tensors: [] });
      }
      box(router, 'Router', 0, 4.4, 0, '#289aff');
      const palette = ['#429bff', '#27e2c2', '#b584ff', '#ff9a55'];
      experts.forEach((expert, i) => {
        box(
          expert,
          `Expert ${i + 1}`,
          (i - (experts.length - 1) / 2) * Math.max(4.6, spacing),
          0.8,
          1,
          palette[i % 4],
        );
        join(router, expert);
        join(expert, merge);
      });
      box(merge, 'Aggregation', 0, -2.65, 2, '#778cfb');
      box(output[0], 'Output', 0, -5.1, 3, '#3aa9ec');
      join(merge, output[0]);
      return {
        nodes,
        edges,
        roots: [],
        stages: [],
        bounds: measureBounds(nodes),
        layerCount: 4,
        depthCount: Math.max(...nodes.map((n) => n.depth)) + 1,
        layerSpacing: spacing,
        branchPointCount: 1,
        branchLaneCount: experts.length,
      };
    }
  }
  const base = layoutModelScene3D(ir, expanded, options);
  if (base.nodes.length === 0) {
    return { ...base, branchPointCount: 0, branchLaneCount: 0 };
  }
  const order = nodeOrderMap(ir);
  const incoming = new Map<string, SceneEdgePlacement[]>();
  const outgoing = new Map<string, SceneEdgePlacement[]>();
  for (const node of base.nodes) {
    incoming.set(node.node.id, []);
    outgoing.set(node.node.id, []);
  }
  for (const edge of base.edges) {
    incoming.get(edge.target)?.push(edge);
    outgoing.get(edge.source)?.push(edge);
  }
  const orderedNodes = [...base.nodes]
    .sort(
      (left, right) =>
        left.layer - right.layer ||
        (order.get(left.node.id) ?? 0) - (order.get(right.node.id) ?? 0),
    )
    .map((placement) => placement.node);
  const roots = orderedNodes.filter((node) => (incoming.get(node.id)?.length ?? 0) === 0);
  let rootIndex = 0;
  const lane = new Map<string, number>();
  const edgeLane = new Map<string, number>();
  for (const node of orderedNodes) {
    const inputs = incoming.get(node.id) ?? [];
    let value: number;
    if (inputs.length === 0) {
      value = rootIndex - (roots.length - 1) / 2;
      rootIndex += 1;
    } else {
      value =
        inputs.reduce((total, edge) => total + (edgeLane.get(edge.id) ?? 0), 0) / inputs.length;
    }
    lane.set(node.id, value);
    const outputs = [...(outgoing.get(node.id) ?? [])].sort(
      (left, right) => (order.get(left.target) ?? 0) - (order.get(right.target) ?? 0),
    );
    if (outputs.length <= 1) {
      for (const edge of outputs) edgeLane.set(edge.id, value);
    } else {
      outputs.forEach((edge, index) => {
        edgeLane.set(edge.id, value + (index - (outputs.length - 1) / 2));
      });
    }
  }
  const laneValues = [...new Set([...lane.values()].map((value) => Number(value.toFixed(4))))].sort(
    (left, right) => left - right,
  );
  const laneIndex = new Map(laneValues.map((value, index) => [value, index]));
  const cellCounts = new Map<string, ModelNode[]>();
  for (const node of orderedNodes) {
    const value = Number((lane.get(node.id) ?? 0).toFixed(4));
    const key = `${base.nodes.find((placement) => placement.node.id === node.id)?.layer ?? 0}:${value}`;
    const cell = cellCounts.get(key);
    if (cell) cell.push(node);
    else cellCounts.set(key, [node]);
  }
  const yOffset = new Map<string, number>();
  for (const cell of cellCounts.values()) {
    cell
      .sort((left, right) => (order.get(left.id) ?? 0) - (order.get(right.id) ?? 0))
      .forEach((node, index) => {
        yOffset.set(node.id, (index - (cell.length - 1) / 2) * SAME_LAYER_GAP);
      });
  }
  const placements = base.nodes.map((placement) => {
    const value = Number((lane.get(placement.node.id) ?? 0).toFixed(4));
    const index = laneIndex.get(value) ?? 0;
    const z = (index - (laneValues.length - 1) / 2) * 0.6;
    return {
      ...placement,
      position: [
        placement.position[0] * 1.23,
        z * 5 + (yOffset.get(placement.node.id) ?? 0),
        z,
      ] as SceneVec3,
    };
  });
  return {
    ...base,
    nodes: placements,
    roots: [],
    stages: [],
    bounds: measureBounds(placements),
    branchPointCount: [...outgoing.values()].filter((edges) => edges.length > 1).length,
    branchLaneCount: laneValues.length,
  };
}

function architectureStageKind(node: ModelNode): NonNullable<SceneNodePlacement['stageKind']> {
  if (node.kind === 'io') return node.io_role === 'input' ? 'input' : 'output';
  if (node.category === 'embedding') return 'embedding';
  if (node.category === 'block') return 'block';
  if (/head|classifier|logits|prediction/i.test(node.name)) return 'head';
  if (node.kind === 'module') return 'module';
  return 'other';
}

function subtreeNodeCount(node: ModelNode, byId: NodeIndex): number {
  let count = 0;
  const stack = [...node.children];
  while (stack.length > 0) {
    const id = stack.pop();
    if (!id) continue;
    const child = byId.get(id);
    if (!child) continue;
    count += 1;
    stack.push(...child.children);
  }
  return count;
}

function architectureGroupSize(
  kind: NonNullable<SceneNodePlacement['stageKind']>,
  groupCount: number,
  descendants: number,
  parameters: number,
): SceneBoxSize {
  const paramScale = 1 + Math.min(0.35, Math.log10(parameters + 1) * 0.04);
  if (kind === 'block') {
    const side = 3.4 + Math.min(2.2, Math.log2(descendants + 1) * 0.44);
    return {
      width: side * (1.1 + Math.min(6, groupCount) * 0.12) * paramScale,
      height: side * 1.24 * paramScale,
      depth: side * 0.84 * paramScale,
    };
  }
  if (kind === 'input' || kind === 'output') {
    return { width: 1.55 * paramScale, height: 4.9 * paramScale, depth: 1.5 * paramScale };
  }
  if (kind === 'embedding') {
    return { width: 2.15 * paramScale, height: 4.1 * paramScale, depth: 1.85 * paramScale };
  }
  if (kind === 'head') {
    return { width: 3.25 * paramScale, height: 3.6 * paramScale, depth: 2.25 * paramScale };
  }
  if (kind === 'module') {
    const side = 2.5 + Math.min(1.6, Math.log2(descendants + 1) * 0.3);
    return {
      width: side * paramScale,
      height: side * 0.86 * paramScale,
      depth: side * 0.8 * paramScale,
    };
  }
  return { width: 2.1 * paramScale, height: 1.9 * paramScale, depth: 1.5 * paramScale };
}

/**
 * Architecture overview: collapse the IR to semantic top-level stages and
 * render repeated top-level modules (for example two Transformer blocks) as
 * one stacked volume. This is intentionally coarser than the node graph: the
 * individual-node details are reachable with the explode / branch modes.
 */
export function layoutArchitectureScene(
  ir: ModelIR,
  options: SceneLayoutOptions = {},
): ModelSceneLayout {
  const layerSpacing = options.layerSpacing ?? DEFAULT_LAYER_SPACING;
  const byId = indexNodes(ir);
  const hidden = new Set(options.hiddenRootIds ?? []);
  const roots = orderedTopLevelNodes(ir).filter((node) => !hidden.has(node.id));
  // ONNX graphs from GNN exports have no nn.Module hierarchy: every op is a
  // top-level node. Rendering one stage block per op would produce 100+
  // columns. Collapse a flat op graph into topology bands while keeping the
  // real IO tensor groups visible on either side.
  const flatGraph = roots.length > 12 && roots.every((node) => node.kind !== 'module');
  const groups: ModelNode[][] = [];
  let flatMeta:
    | {
        label: string;
        detail: string;
        kind: NonNullable<SceneNodePlacement['stageKind']>;
        stackCount: number;
        nodeCount: number;
      }[]
    | null = null;
  if (flatGraph) {
    const inputs = roots.filter((node) => node.kind === 'io' && node.io_role === 'input');
    const outputs = roots.filter((node) => node.kind === 'io' && node.io_role === 'output');
    const ops = roots.filter((node) => node.kind === 'op');
    if (inputs.length > 0) {
      groups.push(inputs);
      flatMeta ??= [];
      flatMeta.push({
        label: `输入 ×${inputs.length}`,
        detail: `${inputs.length} 个张量`,
        kind: 'input',
        stackCount: 1,
        nodeCount: 0,
      });
    }
    if (ops.length > 0) {
      const visibleIds = new Set(roots.map((node) => node.id));
      const rankEdges = buildVisibleEdges(ir, {})
        .filter((edge) => visibleIds.has(edge.source) && visibleIds.has(edge.target))
        .map((edge) => ({
          id: edge.id,
          source: edge.source,
          target: edge.target,
          tensors: edge.tensors,
        }));
      const order = nodeOrderMap(ir);
      const ranks = computeRanks(roots, rankEdges, order, byId);
      const sorted = [...ops].sort(
        (left, right) =>
          (ranks.get(left.id) ?? 0) - (ranks.get(right.id) ?? 0) ||
          (order.get(left.id) ?? 0) - (order.get(right.id) ?? 0),
      );
      const bandCount = Math.min(5, Math.max(4, Math.round(Math.sqrt(ops.length) / 2)));
      const bandSize = Math.max(1, Math.ceil(sorted.length / bandCount));
      const totalBands = Math.max(1, Math.floor((sorted.length - 1) / bandSize) + 1);
      flatMeta ??= [];
      for (let band = 0; band < totalBands; band += 1) {
        const members = sorted.slice(band * bandSize, (band + 1) * bandSize);
        if (members.length === 0) continue;
        const bandRanks = new Set(members.map((node) => ranks.get(node.id) ?? 0));
        groups.push(members);
        flatMeta.push({
          label: `算子阶段 ${band + 1}`,
          detail: `${members.length} 算子 · ${bandRanks.size} 层`,
          kind: 'block',
          stackCount: Math.min(8, Math.max(1, bandRanks.size)),
          nodeCount: members.length,
        });
      }
    }
    if (outputs.length > 0) {
      groups.push(outputs);
      flatMeta ??= [];
      flatMeta.push({
        label: `输出 ×${outputs.length}`,
        detail: `${outputs.length} 个张量`,
        kind: 'output',
        stackCount: 1,
        nodeCount: 0,
      });
    }
  } else {
    for (const root of roots) {
      const previous = groups.at(-1);
      const previousRoot = previous?.[0];
      if (
        previous &&
        previousRoot &&
        root.kind === 'module' &&
        previousRoot.kind === 'module' &&
        previousRoot.op_type === root.op_type &&
        stageName(previousRoot) === stageName(root)
      ) {
        previous.push(root);
      } else {
        groups.push([root]);
      }
    }
  }
  if (groups.length === 0) {
    return {
      nodes: [],
      edges: [],
      roots: [],
      stages: [],
      layerCount: 0,
      depthCount: 0,
      layerSpacing,
      bounds: { center: [0, 0, 0], span: [0, 0, 0], radius: 0 },
    };
  }

  const rootToPlacement = new Map<string, string>();
  const blocks: SceneNodePlacement[] = [];
  for (const [groupIndex, group] of groups.entries()) {
    const primary = group[0];
    const flat = flatMeta?.[groupIndex] ?? null;
    const kind = flat?.kind ?? architectureStageKind(primary);
    const descendants = flat
      ? flat.nodeCount
      : group.reduce((total, root) => total + subtreeNodeCount(root, byId), 0);
    const parameters = group.reduce((total, root) => total + (root.parameters?.total ?? 0), 0);
    const label =
      flat?.label ??
      (kind === 'input'
        ? ir.inputs.length > 1
          ? `Input · ${primary.name}`
          : 'Input'
        : kind === 'output'
          ? ir.outputs.length > 1
            ? `Output · ${primary.name}`
            : 'Output'
          : kind === 'embedding' && group.length === 1
            ? 'Embedding'
            : group.length > 1
              ? `${stageName(primary)} ×${group.length}`
              : primary.name);
    const shape = primary.outputs[0]?.shape ?? primary.inputs[0]?.shape ?? null;
    const detail =
      flat?.detail ??
      (descendants > 0
        ? `${group.length > 1 ? `${group.length} 层 · ` : ''}${descendants} 内部节点`
        : formatShape(shape));
    for (const root of group) rootToPlacement.set(root.id, primary.id);
    blocks.push({
      node: primary,
      position: [0, 0, 0],
      size: architectureGroupSize(kind, flat ? 1 : group.length, descendants, parameters),
      rootId: primary.id,
      layer: blocks.length,
      depth: group.length > 1 ? 1 : 0,
      stageRootIds: group.map((root) => root.id),
      stageLabel: label,
      stageDetail: detail,
      stageKind: kind,
      stageStackCount: flat?.stackCount ?? group.length,
      stageNodeCount: descendants,
      stageParamTotal: parameters,
    });
  }

  // CSS2D labels have a fixed screen size, so stage spacing must be generous
  // enough that neighboring block labels do not collide after perspective fit.
  const gap = Math.max(3.4, layerSpacing * 1.15);
  let cursor = 0;
  for (const block of blocks) {
    cursor += block.size.width / 2;
    block.position[0] = cursor;
    cursor += block.size.width / 2 + gap;
  }
  const totalWidth = cursor - gap;
  for (const block of blocks) block.position[0] -= totalWidth / 2;

  const edgeMap = new Map<string, SceneEdgePlacement>();
  for (const edge of buildVisibleEdges(ir, {})) {
    const sourceGroup = rootToPlacement.get(edge.source);
    const targetGroup = rootToPlacement.get(edge.target);
    if (!sourceGroup || !targetGroup || sourceGroup === targetGroup) continue;
    const key = `${sourceGroup}→${targetGroup}`;
    const existing = edgeMap.get(key);
    if (existing) {
      for (const tensor of edge.tensors) {
        if (!existing.tensors.includes(tensor)) existing.tensors.push(tensor);
      }
    } else {
      edgeMap.set(key, {
        id: `stage:${key}`,
        source: sourceGroup,
        target: targetGroup,
        tensors: [...edge.tensors],
      });
    }
  }

  let depthCount = 0;
  for (const node of ir.nodes) {
    depthCount = Math.max(depthCount, hierarchyDepth(node, byId));
  }
  return {
    nodes: blocks,
    edges: [...edgeMap.values()],
    roots: [],
    stages: [],
    layerCount: blocks.length,
    depthCount: depthCount + 1,
    layerSpacing,
    bounds: measureBounds(blocks),
  };
}
