import type { ModelEdge, ModelIR, ModelNode, TensorSpec } from '../types/model';

export function testTensor(
  name: string,
  shape: (number | string | null)[] | null = [2, 3],
  role: TensorSpec['role'] = 'activation',
): TensorSpec {
  return { name, dtype: 'float32', shape, shape_source: 'declared', role };
}

function testNode(
  partial: Pick<ModelNode, 'id' | 'name' | 'op_type' | 'kind' | 'category'> & Partial<ModelNode>,
): ModelNode {
  return {
    parent_id: null,
    children: [],
    inputs: [],
    outputs: [],
    attributes: {},
    parameters: null,
    io_role: null,
    metadata: {},
    ...partial,
  };
}

/** A small nested graph: input → [block: [attention: a,b], c] → d → output. */
export function makeFixtureIR(): ModelIR {
  const x = testTensor('x', ['batch', 3], 'input');
  const qk = testTensor('qk');
  const probs = testTensor('probs');
  const context = testTensor('context');
  const y = testTensor('y', ['batch', 3], 'output');
  const nodes: ModelNode[] = [
    testNode({
      id: 'io:in',
      name: 'input',
      op_type: 'Input',
      kind: 'io',
      category: 'input',
      io_role: 'input',
      outputs: [x],
    }),
    testNode({
      id: 'module:block',
      name: 'Transformer block',
      op_type: 'TransformerBlock',
      kind: 'module',
      category: 'block',
      children: ['module:attn', 'op:c'],
      inputs: [x],
      outputs: [context],
    }),
    testNode({
      id: 'module:attn',
      name: 'Attention',
      op_type: 'Attention',
      kind: 'module',
      category: 'attention',
      parent_id: 'module:block',
      children: ['op:a', 'op:b'],
      inputs: [x],
      outputs: [context],
    }),
    testNode({
      id: 'op:a',
      name: 'QK matmul',
      op_type: 'MatMul',
      kind: 'op',
      category: 'linear',
      parent_id: 'module:attn',
      inputs: [x],
      outputs: [qk],
      metadata: { onnx_index: 0 },
    }),
    testNode({
      id: 'op:b',
      name: 'Softmax',
      op_type: 'Softmax',
      kind: 'op',
      category: 'activation',
      parent_id: 'module:attn',
      inputs: [qk],
      outputs: [probs],
      metadata: { onnx_index: 1 },
    }),
    testNode({
      id: 'op:c',
      name: 'AV matmul',
      op_type: 'MatMul',
      kind: 'op',
      category: 'linear',
      parent_id: 'module:block',
      inputs: [probs],
      outputs: [context],
      metadata: { onnx_index: 2 },
    }),
    testNode({
      id: 'op:d',
      name: 'Output projection',
      op_type: 'MatMul',
      kind: 'op',
      category: 'linear',
      inputs: [context],
      outputs: [y],
      metadata: { onnx_index: 3 },
    }),
    testNode({
      id: 'io:out',
      name: 'output',
      op_type: 'Output',
      kind: 'io',
      category: 'output',
      io_role: 'output',
      inputs: [y],
    }),
  ];
  const edges: ModelEdge[] = [
    { id: 'e0', source: 'io:in', target: 'op:a', tensor: 'x', source_port: 0, target_port: 0 },
    { id: 'e1', source: 'op:a', target: 'op:b', tensor: 'qk', source_port: 0, target_port: 0 },
    { id: 'e2', source: 'op:b', target: 'op:c', tensor: 'probs', source_port: 0, target_port: 0 },
    { id: 'e3', source: 'op:c', target: 'op:d', tensor: 'context', source_port: 0, target_port: 0 },
    { id: 'e4', source: 'op:d', target: 'io:out', tensor: 'y', source_port: 0, target_port: 0 },
  ];
  return {
    schema_version: '0.1',
    model_id: 'fixture',
    name: 'Fixture',
    framework: 'onnx',
    format: 'onnx',
    version: 'v1',
    nodes,
    edges,
    inputs: [x],
    outputs: [y],
    parameters: [],
    summary: {
      node_count: 4,
      module_count: 2,
      edge_count: edges.length,
      parameter_count: 0,
      total_parameters: 0,
      input_count: 1,
      output_count: 1,
    },
    metadata: {},
  };
}

/** A wide, shallow DAG used to check layout performance on a larger graph. */
export function makeLargeIR(layers = 18, branches = 6): ModelIR {
  const nodes: ModelNode[] = [];
  const edges: ModelEdge[] = [];
  const input = testTensor('input', [2, 3], 'input');
  nodes.push(
    testNode({
      id: 'io:in',
      name: 'input',
      op_type: 'Input',
      kind: 'io',
      category: 'input',
      io_role: 'input',
      outputs: [input],
    }),
  );
  let previous = 'io:in';
  let tensorName = 'input';
  let edgeId = 0;
  for (let layer = 0; layer < layers; layer += 1) {
    const current: string[] = [];
    for (let branch = 0; branch < branches; branch += 1) {
      const id = `op:${layer}:${branch}`;
      const outName = `t:${layer}:${branch}`;
      nodes.push(
        testNode({
          id,
          name: `layer ${layer} · branch ${branch}`,
          op_type: 'MatMul',
          kind: 'op',
          category: 'linear',
          inputs: [testTensor(tensorName)],
          outputs: [testTensor(outName)],
        }),
      );
      edges.push({
        id: `e${edgeId++}`,
        source: previous,
        target: id,
        tensor: tensorName,
        source_port: 0,
        target_port: 0,
      });
      current.push(id);
    }
    // The next layer only follows the first branch, so side branches are leaves.
    // Add one merge so dagre sees real multi-parent nodes.
    if (layer > 0) {
      const mergeId = `merge:${layer}`;
      const mergeOut = `merge:${layer}:out`;
      nodes.push(
        testNode({
          id: mergeId,
          name: `merge ${layer}`,
          op_type: 'Add',
          kind: 'op',
          category: 'elementwise',
          inputs: [testTensor(`t:${layer}:0`), testTensor(`t:${layer}:1`)],
          outputs: [testTensor(mergeOut)],
        }),
      );
      for (const source of current.slice(0, 2)) {
        edges.push({
          id: `e${edgeId++}`,
          source,
          target: mergeId,
          tensor: `t:${layer}:${source.endsWith('0') ? 0 : 1}`,
          source_port: 0,
          target_port: 0,
        });
      }
      previous = mergeId;
      tensorName = mergeOut;
    } else {
      previous = current[0];
      tensorName = `t:${layer}:0`;
    }
  }
  const out = testTensor('output', [2, 3], 'output');
  nodes.push(
    testNode({
      id: 'io:out',
      name: 'output',
      op_type: 'Output',
      kind: 'io',
      category: 'output',
      io_role: 'output',
      inputs: [out],
    }),
  );
  edges.push({
    id: `e${edgeId}`,
    source: previous,
    target: 'io:out',
    tensor: tensorName,
    source_port: 0,
    target_port: 0,
  });
  return {
    schema_version: '0.1',
    model_id: 'large-fixture',
    name: 'Large Fixture',
    framework: 'onnx',
    format: 'onnx',
    version: 'v1',
    nodes,
    edges,
    inputs: [input],
    outputs: [out],
    parameters: [],
    summary: {
      node_count: nodes.filter((node) => node.kind === 'op').length,
      module_count: 0,
      edge_count: edges.length,
      parameter_count: 0,
      total_parameters: 0,
      input_count: 1,
      output_count: 1,
    },
    metadata: {},
  };
}
