import { describe, expect, it } from 'vitest';

import { makeFixtureIR, makeLargeIR, testTensor } from '../test/irFixtures';
import {
  explodableModuleFor,
  layoutBranchScene3D,
  layoutArchitectureScene,
  layoutExplodedModule,
  layoutModelScene3D,
  layoutTensorFocusScene,
  layoutTensorScene3D,
  sceneNodeSize,
  tensorBoxSize,
} from './modelScene3D';

describe('3D structure layout', () => {
  it('lays out the visible graph along topological layers and module lanes', () => {
    const ir = makeFixtureIR();
    const shallow = layoutModelScene3D(ir, { 'module:block': true });
    expect(shallow.nodes.find((item) => item.node.id === 'module:attn')?.depth).toBe(1);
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

  it('encodes hierarchy depth and repeated top-level stages in the architecture layout', () => {
    const ir = makeFixtureIR();
    const layout = layoutModelScene3D(ir, { 'module:block': true, 'module:attn': true });
    const depth = new Map(layout.nodes.map((item) => [item.node.id, item.depth]));
    expect(layout.depthCount).toBe(3);
    expect(depth.get('io:in')).toBe(0);
    expect(depth.get('op:a')).toBe(2);
    expect(depth.get('op:c')).toBe(1);
    expect(layout.stages.length).toBe(4);
    expect(layout.stages.map((stage) => stage.label)).toContain('Transformer block');
    expect(layout.stages[1].center[1]).toBeLessThan(layout.stages[0].center[1]);
    // A parameter-heavy node gets a larger box than a parameter-less peer.
    const heavy = ir.nodes.find((node) => node.id === 'op:a');
    const light = ir.nodes.find((node) => node.id === 'op:b');
    if (!heavy || !light) throw new Error('fixture nodes missing');
    const before = sceneNodeSize(heavy).width;
    heavy.parameters = { total: 1_000_000, trainable: null, weight_names: [] };
    expect(sceneNodeSize(heavy).width).toBeGreaterThan(before);
    expect(sceneNodeSize(heavy).width).toBeGreaterThan(sceneNodeSize(light).width);
  });

  it('explodes the selected module into its direct children and direct edges', () => {
    const ir = makeFixtureIR();
    const exploded = layoutExplodedModule(ir, 'module:attn');
    expect(exploded?.focus).toMatchObject({
      id: 'module:attn',
      opType: 'Attention',
      childCount: 2,
    });
    expect(exploded?.nodes.map((item) => item.node.id).sort()).toEqual(['op:a', 'op:b']);
    expect(exploded?.edges).toHaveLength(1);
    expect(new Set(exploded?.nodes.map((item) => item.position.join(','))).size).toBe(2);
    expect(layoutExplodedModule(ir, 'op:a')).toBeNull();
    expect(explodableModuleFor(ir, 'op:a')?.id).toBe('module:attn');
    expect(explodableModuleFor(ir, null)?.id).toBe('module:block');
  });

  it('maps tensor shapes into scalable 3D volume boxes', () => {
    const ir = makeFixtureIR();
    const softmax = ir.nodes.find((node) => node.id === 'op:b');
    const projection = ir.nodes.find((node) => node.id === 'op:d');
    if (!softmax || !projection) throw new Error('fixture nodes missing');
    softmax.outputs = [testTensor('probs', ['batch', 8, 8], 'activation')];
    projection.outputs = [testTensor('y', ['batch', 8, 48], 'output')];
    expect(tensorBoxSize(projection).height).toBeGreaterThan(tensorBoxSize(softmax).height);
    const tensorLayout = layoutTensorScene3D(ir, {
      'module:block': true,
      'module:attn': true,
    });
    expect(tensorLayout.visibleTensorCount).toBe(5);
    expect(tensorLayout.nodes.find((item) => item.node.id === 'op:d')?.size.height).toBeGreaterThan(
      tensorLayout.nodes.find((item) => item.node.id === 'op:b')?.size.height ?? Infinity,
    );
  });

  it('spreads branch lanes across Z and counts the fork nodes', () => {
    const ir = makeLargeIR(2, 3);
    const layout = layoutBranchScene3D(ir, {});
    expect(layout.branchPointCount ?? 0).toBeGreaterThan(0);
    expect(layout.branchLaneCount ?? 0).toBeGreaterThan(1);
    expect(new Set(layout.nodes.map((item) => item.position[2])).size).toBeGreaterThan(1);
    expect(layout.bounds.span[2]).toBeGreaterThan(0);
  });

  it('collapses top-level stages into labeled volume blocks and stage links', () => {
    const ir = makeFixtureIR();
    const architecture = layoutArchitectureScene(ir);
    expect(architecture.nodes.map((item) => item.stageLabel)).toEqual([
      'Input',
      'Transformer block',
      'Output projection',
      'Output',
    ]);
    expect(architecture.nodes[0].stageDetail).toBe('[batch, 3]');
    expect(architecture.nodes[1].stageNodeCount).toBe(4);
    expect(architecture.nodes[1].stageDetail).toContain('4 内部节点');
    expect(architecture.nodes[1].size.width).toBeGreaterThan(architecture.nodes[0].size.width);
    expect(architecture.edges.map((edge) => [edge.source, edge.target])).toEqual([
      ['io:in', 'module:block'],
      ['module:block', 'op:d'],
      ['op:d', 'io:out'],
    ]);
  });

  it('focuses Tensor mode on one selected node volume', () => {
    const ir = makeFixtureIR();
    const tensor = layoutTensorFocusScene(ir, 'op:b');
    expect(tensor?.nodes.map((item) => item.node.id)).toEqual(['op:b']);
    expect(tensor?.nodes).toHaveLength(1);
    expect(tensor?.visibleTensorCount).toBe(1);
    expect(tensor?.edges).toEqual([]);
    expect(layoutTensorFocusScene(ir, null)).toBeNull();
  });

  it('collapses a flat ONNX op graph into topology bands instead of 100+ stage blocks', () => {
    const ir = makeLargeIR(3, 4);
    const layout = layoutArchitectureScene(ir);
    expect(layout.nodes[0].stageLabel).toBe('输入 ×1');
    expect(layout.nodes.at(-1)?.stageLabel).toBe('输出 ×1');
    expect(layout.nodes.length).toBeGreaterThan(3);
    expect(layout.nodes.length).toBeLessThan(10);
    expect(layout.nodes.slice(1, -1).every((block) => block.stageKind === 'block')).toBe(true);
    expect(layout.nodes.slice(1, -1).every((block) => block.stageStackCount !== undefined)).toBe(
      true,
    );
    const grouped = layout.nodes.flatMap((block) => block.stageRootIds ?? []);
    expect(new Set(grouped).size).toBe(ir.nodes.length);
    expect(grouped.length).toBe(ir.nodes.length);
  });
});
