import { describe, expect, it } from 'vitest';

import { getVisibleNodeIds, indexNodes, buildVisibleEdges } from '../../lib/graph';
import { makeFixtureIR, makeLargeIR } from '../../test/irFixtures';
import type { ModelFlowNode } from './dagreLayout';
import { layoutFlowGraph, nodeSize } from './dagreLayout';

function expectNoOverlap(nodes: ModelFlowNode[]) {
  for (let i = 0; i < nodes.length; i += 1) {
    for (let j = i + 1; j < nodes.length; j += 1) {
      const a = nodes[i];
      const b = nodes[j];
      const aSize = nodeSize(a.data.node);
      const bSize = nodeSize(b.data.node);
      const overlaps =
        a.position.x < b.position.x + bSize.width &&
        a.position.x + aSize.width > b.position.x &&
        a.position.y < b.position.y + bSize.height &&
        a.position.y + aSize.height > b.position.y;
      expect(overlaps, `${a.id} overlaps ${b.id}`).toBe(false);
    }
  }
}

function expectNoNaNPositions(nodes: ModelFlowNode[]) {
  for (const node of nodes) {
    expect(Number.isFinite(node.position.x)).toBe(true);
    expect(Number.isFinite(node.position.y)).toBe(true);
  }
}

describe('dagre layout', () => {
  it('lays out every visible node with no overlaps in all fixture expansion states', () => {
    const ir = makeFixtureIR();
    const byId = indexNodes(ir);
    const expansionStates: Record<string, boolean>[] = [
      {},
      { 'module:block': true },
      { 'module:block': true, 'module:attn': true },
    ];
    for (const expanded of expansionStates) {
      const { nodes, edges } = layoutFlowGraph(ir, expanded);
      expect(nodes.map((node) => node.id).sort()).toEqual(
        [...getVisibleNodeIds(ir, expanded, byId)].sort(),
      );
      expect(edges.map((edge) => `${edge.source}->${edge.target}`)).toEqual(
        buildVisibleEdges(ir, expanded, byId).map((edge) => `${edge.source}->${edge.target}`),
      );
      expectNoNaNPositions(nodes);
      expectNoOverlap(nodes);
    }
  });

  it('returns deterministic positions and sizes for the same expansion state', () => {
    const ir = makeFixtureIR();
    const first = layoutFlowGraph(ir, {});
    const second = layoutFlowGraph(ir, {});
    expect(first.nodes.map((node) => [node.id, node.position, node.style])).toEqual(
      second.nodes.map((node) => [node.id, node.position, node.style]),
    );
    expect(first.nodes.find((node) => node.id === 'module:block')?.style).toEqual({
      width: 244,
      height: 94,
    });
  });

  it('keeps a multi-branch, multi-layer graph readable and overlap-free', () => {
    const ir = makeLargeIR(6, 5);
    const { nodes, edges } = layoutFlowGraph(ir, {});
    expect(nodes.length).toBeGreaterThan(30);
    expect(edges.length).toBeGreaterThan(20);
    expectNoNaNPositions(nodes);
    expectNoOverlap(nodes);
  });

  it('lays out a 150+ node branching graph within an interactive budget', () => {
    const ir = makeLargeIR(24, 6);
    const started = Date.now();
    const { nodes } = layoutFlowGraph(ir, {});
    const elapsed = Date.now() - started;
    expect(nodes.length).toBeGreaterThan(140);
    expect(elapsed).toBeLessThan(3000);
    expectNoNaNPositions(nodes);
  });
});
