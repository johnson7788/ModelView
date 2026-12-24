import { describe, expect, it } from 'vitest';

import type { ModelEdge, ModelIR, ModelNode, TensorSpec } from '../types/model';
import { buildDiffOverlay, buildModelDiff } from './modelDiff';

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
});
