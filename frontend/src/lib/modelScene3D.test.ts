import { describe, expect, it } from 'vitest';

import { makeFixtureIR } from '../test/irFixtures';
import { layoutModelScene3D } from './modelScene3D';

describe('3D structure layout', () => {
  it('lays out the visible graph along topological layers and module lanes', () => {
    const ir = makeFixtureIR();
    const layout = layoutModelScene3D(ir, { 'module:block': true, 'module:attn': true });
    expect(layout.nodes.map((item) => item.node.id).sort()).toEqual(
      ['io:in', 'op:a', 'op:b', 'op:c', 'op:d', 'io:out'].sort(),
    );
    expect(layout.nodes.find((item) => item.node.id === 'io:in')?.layer).toBe(0);
    expect(layout.nodes.find((item) => item.node.id === 'io:out')?.layer).toBe(5);
    expect(layout.layerCount).toBe(6);
    expect(layout.edges).toHaveLength(5);
    // Children of the expanded block share its module lane; input/output get
    // their own top-level lanes in z.
    const blockChildren = layout.nodes.filter((item) => item.rootId === 'module:block');
    expect(new Set(blockChildren.map((item) => item.position[2])).size).toBe(1);
    expect(new Set(layout.nodes.map((item) => item.position[2])).size).toBe(4);
    expect(new Set(layout.nodes.map((item) => item.position.join(','))).size).toBe(6);
    const layerById = new Map(layout.nodes.map((item) => [item.node.id, item.layer]));
    expect(
      layout.edges.every(
        (edge) => (layerById.get(edge.target) ?? 0) > (layerById.get(edge.source) ?? 0),
      ),
    ).toBe(true);
  });

  it('increases only the layer-axis spread when layer spacing changes', () => {
    const ir = makeFixtureIR();
    const compact = layoutModelScene3D(ir, { 'module:block': true, 'module:attn': true });
    const wide = layoutModelScene3D(
      ir,
      { 'module:block': true, 'module:attn': true },
      {
        layerSpacing: 9,
      },
    );
    const xSpan = (layout: typeof compact) =>
      Math.max(...layout.nodes.map((item) => item.position[0])) -
      Math.min(...layout.nodes.map((item) => item.position[0]));
    expect(wide.layerSpacing).toBe(9);
    expect(xSpan(wide)).toBeGreaterThan(xSpan(compact) * 1.5);
    expect(wide.nodes.map((item) => item.position[1])).toEqual(
      compact.nodes.map((item) => item.position[1]),
    );
    expect(wide.nodes.map((item) => item.position[2])).toEqual(
      compact.nodes.map((item) => item.position[2]),
    );
  });

  it('hides a whole module layer and its edges, and is deterministic', () => {
    const ir = makeFixtureIR();
    const expanded = { 'module:block': true };
    const first = layoutModelScene3D(ir, expanded);
    const second = layoutModelScene3D(ir, expanded);
    expect(second.nodes.map((item) => ({ id: item.node.id, p: item.position }))).toEqual(
      first.nodes.map((item) => ({ id: item.node.id, p: item.position })),
    );
    const hidden = layoutModelScene3D(ir, expanded, { hiddenRootIds: ['module:block'] });
    expect(hidden.nodes.some((item) => item.rootId === 'module:block')).toBe(false);
    expect(hidden.edges.every((edge) => edge.source !== 'module:block')).toBe(true);
    expect(hidden.nodes.length).toBeLessThan(first.nodes.length);
  });

  it('uses hierarchy depth for a module-tree-only fallback with no edges', () => {
    const ir = makeFixtureIR();
    ir.edges = [];
    ir.summary.edge_count = 0;
    // Expanded modules are hidden, so a collapsed block is the top-level node
    // and all its descendants follow the parent chain for depth.
    const layout = layoutModelScene3D(ir, { 'module:block': true });
    const layers = new Map(layout.nodes.map((item) => [item.node.id, item.layer]));
    expect(layers.get('io:in')).toBe(0);
    expect(layers.get('module:attn')).toBe(1);
    expect(layers.get('op:c')).toBe(1);
    expect(layers.get('op:a')).toBeUndefined();
  });
});
