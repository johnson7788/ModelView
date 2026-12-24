import dagre from '@dagrejs/dagre';
import { MarkerType, Position, type Edge, type Node } from '@xyflow/react';

import { buildVisibleEdges, getVisibleNodeIds, indexNodes } from '../../lib/graph';
import type { DiffStatus } from '../../lib/modelDiff';
import type { ModelIR, ModelNode } from '../../types/model';

export type ModelFlowNodeData = Record<string, unknown> & {
  node: ModelNode;
  expanded: boolean;
  diff?: DiffStatus;
};

export type ModelFlowNode = Node<ModelFlowNodeData, 'model'>;

export type ModelFlowEdgeData = Record<string, unknown> & {
  tensors: string[];
  diff?: DiffStatus;
};

export type ModelFlowEdge = Edge<ModelFlowEdgeData>;

export interface NodeSize {
  width: number;
  height: number;
}

export function nodeSize(node: ModelNode): NodeSize {
  if (node.kind === 'module') return { width: 244, height: 94 };
  if (node.kind === 'io') return { width: 208, height: 70 };
  return { width: 236, height: 88 };
}

export function layoutFlowGraph(
  ir: ModelIR,
  expanded: Record<string, boolean>,
): { nodes: ModelFlowNode[]; edges: ModelFlowEdge[] } {
  const byId = indexNodes(ir);
  const visibleIds = getVisibleNodeIds(ir, expanded, byId);
  const visibleEdges = buildVisibleEdges(ir, expanded, byId);

  const graph = new dagre.graphlib.Graph();
  graph.setGraph({
    rankdir: 'TB',
    nodesep: 30,
    ranksep: 54,
    marginx: 24,
    marginy: 24,
  });
  graph.setDefaultEdgeLabel(() => ({}));

  for (const id of visibleIds) {
    const node = byId.get(id);
    if (!node) continue;
    graph.setNode(id, nodeSize(node));
  }
  for (const edge of visibleEdges) graph.setEdge(edge.source, edge.target);
  dagre.layout(graph);

  const nodes: ModelFlowNode[] = [];
  for (const id of visibleIds) {
    const node = byId.get(id);
    const point = graph.node(id) as { x: number; y: number; width: number; height: number };
    if (!node || !point) continue;
    const size = nodeSize(node);
    nodes.push({
      id,
      type: 'model',
      position: { x: point.x - size.width / 2, y: point.y - size.height / 2 },
      style: { width: size.width, height: size.height },
      data: { node, expanded: expanded[id] === true },
      sourcePosition: Position.Bottom,
      targetPosition: Position.Top,
    });
  }

  const edges: ModelFlowEdge[] = visibleEdges.map((edge) => ({
    id: edge.id,
    source: edge.source,
    target: edge.target,
    type: 'smoothstep',
    data: { tensors: edge.tensors },
    markerEnd: {
      type: MarkerType.ArrowClosed,
      width: 13,
      height: 13,
      color: '#4d93e8',
    },
    style: { stroke: '#31577d', strokeWidth: 1.25 },
  }));

  return { nodes, edges };
}
