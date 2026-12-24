import { describe, expect, it } from 'vitest';

import { makeFixtureIR } from '../test/irFixtures';
import {
  buildFlowSteps,
  defaultSelectionId,
  orderedChildren,
  orderedTopLevelNodes,
  parameterDistribution,
} from './modelInsight';

describe('model insight ordering', () => {
  it('orders top-level nodes by their leaf onnx index', () => {
    const ir = makeFixtureIR();
    expect(orderedTopLevelNodes(ir).map((node) => node.id)).toEqual([
      'io:in',
      'module:block',
      'op:d',
      'io:out',
    ]);
    const block = ir.nodes.find((node) => node.id === 'module:block')!;
    expect(orderedChildren(ir, block).map((node) => node.id)).toEqual(['module:attn', 'op:c']);
    expect(defaultSelectionId(ir)).toBe('module:attn');
  });

  it('also honors the PyTorch FX order_index fallback', () => {
    const ir = makeFixtureIR();
    for (const node of ir.nodes) {
      if (typeof node.metadata.onnx_index === 'number') {
        node.metadata.order_index = node.metadata.onnx_index;
        delete node.metadata.onnx_index;
      }
    }
    expect(orderedTopLevelNodes(ir).map((node) => node.id)).toEqual([
      'io:in',
      'module:block',
      'op:d',
      'io:out',
    ]);
  });
});

describe('structural flow storyboard', () => {
  it('turns the fixture into Input → Transformer block → Output projection → Output', () => {
    const steps = buildFlowSteps(makeFixtureIR());
    expect(steps.map((step) => step.label)).toEqual([
      'Input',
      'Transformer block',
      'Output projection',
      'Output',
    ]);
    expect(steps.map((step) => step.tone)).toEqual(['input', 'block', 'head', 'output']);
    expect(steps[0].targetId).toBe('io:in');
    expect(steps[1].targetId).toBe('module:block');
    expect(steps[0].sublabel).toBe('(batch, 3)');
  });

  it('uses a label-only group for consecutive repeated modules', () => {
    const ir = makeFixtureIR();
    const block = ir.nodes.find((node) => node.id === 'module:block')!;
    const copy = {
      ...block,
      id: 'module:block:2',
      name: 'Transformer block 2',
    };
    ir.nodes.push(copy);
    ir.summary.module_count += 1;
    const steps = buildFlowSteps(ir);
    expect(steps.map((step) => step.label)).toEqual([
      'Input',
      'Transformer blocks',
      'Output projection',
      'Output',
    ]);
    expect(steps[1].sublabel).toBe('×2');
  });
});

describe('parameter distribution', () => {
  it('aggregates weights by top-level consuming block or op', () => {
    const ir = makeFixtureIR();
    ir.parameters = [
      {
        name: 'a-weight',
        dtype: 'float32',
        shape: [4, 5],
        count: 20,
        consumers: ['op:a'],
      },
      {
        name: 'c-weight',
        dtype: 'float32',
        shape: [10],
        count: 10,
        consumers: ['op:c'],
      },
      {
        name: 'd-weight',
        dtype: 'float32',
        shape: [20],
        count: 20,
        consumers: ['op:d'],
      },
    ];
    const slices = parameterDistribution(ir);
    expect(slices).toHaveLength(2);
    expect(slices[0]).toMatchObject({
      id: 'module:block',
      count: 30,
      percent: 60,
    });
    expect(slices[1]).toMatchObject({
      id: 'op:d',
      label: 'Output projection',
      count: 20,
      percent: 40,
    });
    expect(slices.map((slice) => slice.color)).toEqual(['#45c7ff', '#54d8a3']);
  });
});
