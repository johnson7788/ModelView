import { describe, expect, it } from 'vitest';

import type { ModelIR } from '../types/model';
import { buildModelDiffAsync, shouldUseModelDiffWorker } from './modelDiffAsync';

function fakeIr(nodeCount: number): ModelIR {
  return {
    schema_version: '1.0',
    model_id: 'm',
    name: 'model',
    framework: 'pytorch',
    format: 'pytorch',
    version: 'v1',
    nodes: Array.from({ length: nodeCount }, () => ({}) as never),
    edges: [],
    inputs: [],
    outputs: [],
    parameters: [],
    summary: {
      node_count: 0,
      module_count: 0,
      edge_count: 0,
      parameter_count: 0,
      total_parameters: 0,
      input_count: 0,
      output_count: 0,
    },
    metadata: {},
  };
}

describe('model diff async entry', () => {
  it('routes small comparisons to the synchronous fallback and large pairs to a worker', () => {
    expect(shouldUseModelDiffWorker(fakeIr(10), fakeIr(10))).toBe(false);
    expect(shouldUseModelDiffWorker(fakeIr(300), fakeIr(300))).toBe(true);
  });

  it('resolves small model diff through the async wrapper without a Worker', async () => {
    const left = fakeIr(0);
    const right = fakeIr(0);
    const diff = await buildModelDiffAsync(left, right);
    expect(diff.nodes).toEqual([]);
    expect(diff.stats.candidateComparisons).toBe(0);
  });
});
