import { describe, expect, it } from 'vitest';

import type { ModelEdge, ModelIR, ModelNode } from '../types/model';
import {
  buildStructureSvg,
  serializeModelIr,
  validateExportRoundTrip,
  validateModelIrContract,
} from './modelExport';

function makeNode(id: string, name: string): ModelNode {
  return {
    id,
    name,
    op_type: 'Linear',
    category: 'linear',
    kind: 'op',
    parent_id: null,
    children: [],
    inputs: [],
    outputs: [],
    attributes: {},
    parameters: null,
    io_role: null,
    metadata: {},
  };
}

function makeIr(): ModelIR {
  const nodes = [makeNode('a', 'first layer'), makeNode('b', 'second layer')];
  const edges: ModelEdge[] = [
    { id: 'e1', source: 'a', target: 'b', tensor: 'x', source_port: 0, target_port: 0 },
  ];
  return {
    schema_version: '1.0',
    model_id: 'model-1',
    name: 'Export Test',
    framework: 'pytorch',
    format: 'pytorch',
    version: 'v1',
    nodes,
    edges,
    inputs: [],
    outputs: [],
    parameters: [],
    summary: {
      node_count: 2,
      module_count: 0,
      edge_count: 1,
      parameter_count: 0,
      total_parameters: 0,
      input_count: 0,
      output_count: 0,
    },
    metadata: {},
  };
}

describe('model export', () => {
  it('serializes the exact Model IR JSON and validates the round trip', () => {
    const ir = makeIr();
    const text = serializeModelIr(ir);
    const result = validateExportRoundTrip(ir, text);
    expect(result.ok).toBe(true);
    expect(result.nodeCount).toBe(2);
    expect(result.edgeCount).toBe(1);
    expect(JSON.parse(text)).toEqual(ir);
    expect(validateModelIrContract(ir)).toEqual([]);
    const broken = { ...ir, summary: { ...ir.summary, edge_count: 99 } };
    expect(validateExportRoundTrip(ir, JSON.stringify(broken)).ok).toBe(false);
  });

  it('produces a self-contained SVG with every visible node and edge plus diff statuses', () => {
    const ir = makeIr();
    const result = buildStructureSvg(
      ir,
      {},
      {
        nodeStatus: { a: 'modified', b: 'unchanged' },
        edgeStatus: { e1: 'removed' },
      },
    );
    expect(result.svg.startsWith('<svg')).toBe(true);
    expect(result.width).toBeGreaterThan(300);
    expect(result.height).toBeGreaterThan(200);
    expect(result.svg).toContain('data-node-id="a"');
    expect(result.svg).toContain('data-node-id="b"');
    expect(result.svg).toContain('data-edge-id="ve:a→b"');
    expect(result.svg).toContain('data-diff-status="modified"');
    expect(result.svg).toContain('data-diff-status="removed"');
    expect(result.svg).toContain('Export Test');
    expect(result.svg).toContain('aria-label="Export Test v1 结构图"');
  });
});
