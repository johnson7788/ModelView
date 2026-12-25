import { describe, expect, it } from 'vitest';

import type { ModelEdge, ModelIR, ModelNode, TensorSpec } from '../types/model';
import { MODEL_DIFF_LIMITS, buildDiffOverlay, buildModelDiff } from './modelDiff';

function tensor(dtype: string, shape: number[]): TensorSpec {
  return { name: 'x', dtype, shape, shape_source: 'inferred', role: 'activation' };
}

function node(id: string, name: string, overrides: Partial<ModelNode> = {}): ModelNode {
  return {
    id,
    name,
    op_type: 'Linear',
    category: 'linear',
    kind: 'op',
    parent_id: null,
    children: [],
    inputs: [tensor('float32', [2, 4])],
    outputs: [tensor('float32', [2, 4])],
    attributes: {},
    parameters: { total: 20, trainable: 20, weight_names: [] },
    io_role: null,
    metadata: {},
    ...overrides,
  };
}

function edge(id: string, source: string, target: string, name = 'x'): ModelEdge {
  return { id, source, target, tensor: name, source_port: 0, target_port: 0 };
}

function ir(nodes: ModelNode[], edges: ModelEdge[]): ModelIR {
  return {
    schema_version: '1.0',
    model_id: 'm',
    name: 'model',
    framework: 'pytorch',
    format: 'pytorch',
    version: 'v1',
    nodes,
    edges,
    inputs: [],
    outputs: [],
    parameters: [],
    summary: {
      node_count: nodes.length,
      module_count: nodes.filter((item) => item.kind === 'module').length,
      edge_count: edges.length,
      parameter_count: 0,
      total_parameters: nodes.reduce((sum, item) => sum + (item.parameters?.total ?? 0), 0),
      input_count: 0,
      output_count: 0,
    },
    metadata: {},
  };
}

describe('buildModelDiff', () => {
  it('matches by id and reports modified values plus added / removed nodes and edges', () => {
    const left = ir(
      [
        node('a', 'a'),
        node('b', 'b', { op_type: 'GELU' }),
        node('gone', 'gone', {
          op_type: 'Dropout',
          category: 'other',
          inputs: [tensor('float32', [9, 9])],
          outputs: [tensor('float32', [9, 9])],
          parameters: null,
        }),
      ],
      [edge('e0', 'a', 'b'), edge('e1', 'a', 'gone', 'old')],
    );
    const right = ir(
      [
        node('a', 'a', { outputs: [tensor('float32', [2, 8])] }),
        node('b', 'b'),
        node('new', 'new', {
          op_type: 'Embedding',
          category: 'embedding',
          inputs: [tensor('int64', [4])],
          outputs: [tensor('float32', [4, 3])],
          parameters: null,
        }),
      ],
      [edge('e0', 'a', 'b'), edge('e2', 'b', 'new')],
    );
    const diff = buildModelDiff(left, right);
    expect(diff.summary.nodes).toEqual({
      unchanged: 0,
      added: 1,
      removed: 1,
      modified: 2,
      uncertain: 0,
    });
    expect(diff.summary.edges.added).toBe(1);
    expect(diff.summary.edges.removed).toBe(1);
    const modified = diff.nodes.find((item) => item.leftId === 'a');
    expect(modified?.status).toBe('modified');
    expect(modified?.changes.some((change) => change.field === 'outputs')).toBe(true);
    expect(diff.nodeStatusByRightId.new).toBe('added');
    expect(diff.nodeStatusByLeftId.gone).toBe('removed');
  });

  it('calls an edge modified when the same endpoints change tensor or port', () => {
    const left = ir([node('a', 'a'), node('b', 'b')], [edge('e0', 'a', 'b', 'old')]);
    const right = ir([node('a', 'a'), node('b', 'b')], [edge('e0', 'a', 'b', 'new')]);
    const diff = buildModelDiff(left, right);
    expect(diff.edges).toHaveLength(1);
    expect(diff.edges[0].status).toBe('modified');
    expect(diff.edges[0].changes.map((change) => change.field)).toContain('tensor');
  });

  it('keeps removed and added edge keys unique even when their local ids collide', () => {
    const left = ir([node('a', 'a'), node('b', 'b')], [edge('e0', 'a', 'b', 'old')]);
    const right = ir([node('a', 'a'), node('b', 'b')], [edge('e0', 'b', 'a', 'new')]);
    const diff = buildModelDiff(left, right);
    expect(new Set(diff.edges.map((item) => item.key)).size).toBe(diff.edges.length);
    expect(diff.edges.map((item) => item.status).sort()).toEqual(['added', 'removed']);
  });

  it('marks an ambiguous pair as uncertain instead of inventing a match', () => {
    const left = ir([node('l1', 'foo'), node('l2', 'bar')], []);
    const right = ir([node('r1', 'baz'), node('r2', 'qux')], []);
    const diff = buildModelDiff(left, right);
    expect(diff.summary.nodes.uncertain).toBe(2);
    expect(diff.uncertainPairs).toHaveLength(2);
    expect(diff.summary.nodes.added).toBe(0);
    expect(diff.summary.nodes.removed).toBe(0);
    expect(diff.nodeStatusByLeftId.l1).toBe('uncertain');
  });

  it('accepts a confident unique fuzzy match and records the rename', () => {
    const left = ir([node('x', 'encoder.layer.proj')], []);
    const right = ir([node('y', 'encoder.layer.projection')], []);
    const diff = buildModelDiff(left, right);
    expect(diff.uncertainPairs).toHaveLength(0);
    expect(diff.nodes[0].status).toBe('modified');
    expect(diff.nodes[0].matchedBy).toBe('similarity');
    expect(diff.nodes[0].changes.some((change) => change.field === 'name')).toBe(true);
  });

  it('builds a union overlay containing right nodes and left-only removed ghosts', () => {
    const left = ir(
      [
        node('same', 'same'),
        node('gone', 'gone', {
          op_type: 'Dropout',
          category: 'other',
          inputs: [tensor('float32', [9, 9])],
          outputs: [tensor('float32', [9, 9])],
          parameters: null,
        }),
      ],
      [],
    );
    const right = ir(
      [
        node('same', 'same'),
        node('new', 'new', {
          op_type: 'Embedding',
          category: 'embedding',
          inputs: [tensor('int64', [4])],
          outputs: [tensor('float32', [4, 3])],
          parameters: null,
        }),
      ],
      [],
    );
    const diff = buildModelDiff(left, right);
    const view = buildDiffOverlay(left, right, diff);
    expect(view.ir.nodes.map((item) => item.id).sort()).toEqual(['gone', 'new', 'same']);
    expect(view.overlay.nodeStatus.gone).toBe('removed');
    expect(view.overlay.nodeStatus.new).toBe('added');
    expect(view.overlay.nodeStatus.same).toBe('unchanged');
  });

  it('detects parent/children movement, trainable changes, and weight detail shape changes', () => {
    const left = ir(
      [
        node('encoder', 'encoder', {
          kind: 'module',
          op_type: 'Encoder',
          category: 'block',
          children: ['x'],
        }),
        node('decoder', 'decoder', {
          kind: 'module',
          op_type: 'Decoder',
          category: 'block',
          children: [],
        }),
        node('x', 'x', {
          parent_id: 'encoder',
          parameters: { total: 4, trainable: 4, weight_names: ['w'] },
        }),
      ],
      [],
    );
    const right = ir(
      [
        node('encoder', 'encoder', {
          kind: 'module',
          op_type: 'Encoder',
          category: 'block',
          children: [],
        }),
        node('decoder', 'decoder', {
          kind: 'module',
          op_type: 'Decoder',
          category: 'block',
          children: ['x'],
        }),
        node('x', 'x', {
          parent_id: 'decoder',
          parameters: { total: 4, trainable: 2, weight_names: ['w'] },
        }),
      ],
      [],
    );
    left.parameters = [{ name: 'w', dtype: 'float32', shape: [2, 2], count: 4, consumers: ['x'] }];
    right.parameters = [{ name: 'w', dtype: 'float32', shape: [1, 4], count: 4, consumers: ['x'] }];
    const diff = buildModelDiff(left, right);
    const moved = diff.nodes.find((item) => item.leftId === 'x');
    expect(moved?.status).toBe('modified');
    expect(moved?.changes.map((change) => change.field)).toEqual(
      expect.arrayContaining(['parent_id', 'parameters.trainable', 'parameters.details']),
    );
    expect(
      diff.nodes
        .find((item) => item.leftId === 'encoder')
        ?.changes.some((change) => change.field === 'children'),
    ).toBe(true);
    expect(
      diff.nodes
        .find((item) => item.leftId === 'decoder')
        ?.changes.some((change) => change.field === 'children'),
    ).toBe(true);
  });

  it('propagates uncertain node matching to every touching connection', () => {
    const left = ir([node('a', 'a'), node('u', 'foo')], [edge('e0', 'a', 'u')]);
    const right = ir([node('a', 'a'), node('v', 'bar')], [edge('e0', 'a', 'v')]);
    const diff = buildModelDiff(left, right);
    expect(diff.summary.nodes.uncertain).toBe(1);
    expect(diff.summary.edges).toEqual({
      unchanged: 0,
      added: 0,
      removed: 0,
      modified: 0,
      uncertain: 2,
    });
    expect(diff.edgeStatusByLeftId.e0).toBe('uncertain');
    expect(diff.edgeStatusByRightId.e0).toBe('uncertain');
    expect(new Set(diff.edges.map((item) => item.key)).size).toBe(diff.edges.length);
    const view = buildDiffOverlay(left, right, diff);
    expect(view.overlay.nodeStatus.u).toBe('uncertain');
    expect(view.overlay.nodeStatus.v).toBe('uncertain');
    const ids = new Set(view.ir.nodes.map((item) => item.id));
    expect(view.ir.edges.every((item) => ids.has(item.source) && ids.has(item.target))).toBe(true);
    expect(
      view.ir.edges.filter((item) => view.overlay.edgeStatus[item.id] === 'uncertain'),
    ).toHaveLength(2);
  });

  it('remaps a removed edge endpoint through a confirmed fuzzy node match', () => {
    const left = ir(
      [
        node('l_anchor', 'encoder.layer.projection'),
        node('l_removed', 'old tail', {
          op_type: 'Dropout',
          category: 'other',
          inputs: [tensor('float32', [9, 9])],
          outputs: [tensor('float32', [9, 9])],
          parameters: null,
        }),
      ],
      [edge('e1', 'l_anchor', 'l_removed')],
    );
    const right = ir([node('r_anchor', 'encoder.layer.proj')], []);
    const diff = buildModelDiff(left, right);
    expect(diff.nodeStatusByRightId.r_anchor).toBe('modified');
    const view = buildDiffOverlay(left, right, diff);
    const ids = new Set(view.ir.nodes.map((item) => item.id));
    expect(ids.has('l_removed')).toBe(true);
    const remapped = view.ir.edges.find((item) => item.id === 'diff-left:e1');
    expect(remapped?.source).toBe('r_anchor');
    expect(remapped?.target).toBe('l_removed');
    expect(view.ir.edges.every((item) => ids.has(item.source) && ids.has(item.target))).toBe(true);
  });

  it('bounds fuzzy candidate work for 1000-node models and uses the limited path', () => {
    const leftNodes = Array.from({ length: 1000 }, (_, index) =>
      node(`l${index}`, `layer${index}`),
    );
    const rightNodes = Array.from({ length: 1000 }, (_, index) =>
      node(`r${index}`, `layer${index}`),
    );
    const diff = buildModelDiff(ir(leftNodes, []), ir(rightNodes, []));
    expect(diff.stats.candidateComparisons).toBeLessThanOrEqual(
      1000 * MODEL_DIFF_LIMITS.maxCandidatesPerNode,
    );
    expect(diff.stats.candidateLimitHit).toBe(true);
  });

  it('bounds fuzzy candidate work for 5000-node models (regression against O(n³))', () => {
    const leftNodes = Array.from({ length: 5000 }, (_, index) =>
      node(`l${index}`, `layer${index}`),
    );
    const rightNodes = Array.from({ length: 5000 }, (_, index) =>
      node(`r${index}`, `layer${index}`),
    );
    const started = performance.now();
    const diff = buildModelDiff(ir(leftNodes, []), ir(rightNodes, []));
    const elapsedMs = performance.now() - started;
    expect(diff.stats.candidateComparisons).toBeLessThanOrEqual(
      5000 * MODEL_DIFF_LIMITS.maxCandidatesPerNode,
    );
    expect(diff.stats.candidateLimitHit).toBe(true);
    expect(elapsedMs).toBeLessThan(8000);
  }, 20000);
});
