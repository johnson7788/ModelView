import { describe, expect, it } from 'vitest';

import { findModuleExplanation, MODULE_EXPLANATION_ENTRIES } from './moduleExplanations';

const EXAMPLE_OP_TYPES = [
  'Add',
  'Gather',
  'Input',
  'LayerNormalization',
  'MatMul',
  'Mul',
  'Output',
  'Relu',
  'Softmax',
  'Transpose',
  'Attention',
  'FFN',
  'TransformerBlock',
  'Embedding',
  'LayerNorm',
  'Linear',
  'ReLU',
  'add',
  'matmul',
  'softmax',
  'transpose',
  'truediv',
  'EncoderBlock',
  'FeedForward',
  'MiniAttention',
  'GELU',
  'NonDynamicallyQuantizableLinear',
  'getitem',
  'MultiheadAttention',
  'SelfAttentionBlock',
  'Sequential',
  'eq',
  'mul',
  'sum',
  'topk',
  'where',
  'zeros_like',
  'Expert',
  'ModuleList',
  'SparseMoEBlock',
  'TopKRouter',
  'Conv2d',
  'Dropout',
  'cat',
  'flatten',
  'mean',
  'CrossModalAttentionFusion',
  'TextEncoder',
  'VisionEncoder',
  'JEPAWorldModel',
  'JEPAEncoder',
  'JEPAPredictorBlock',
  'unsqueeze',
  'DecoderStack',
  'RMSNorm',
];

function normalized(opType: string): string {
  return opType
    .replace(/^.*::/, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '');
}

describe('moduleExplanations', () => {
  it('explains Softmax as both a definition and an attention role', () => {
    const explanation = findModuleExplanation('Softmax');
    expect(explanation?.label).toContain('Softmax');
    expect(explanation?.summary).toContain('概率分布');
    expect(explanation?.role).toContain('注意力');
    expect(explanation?.cues?.length).toBeGreaterThan(0);
    expect(findModuleExplanation('softmax')).toBe(explanation);
    expect(findModuleExplanation('onnx::Softmax')).toBe(explanation);
  });

  it('covers every operator and module type used by the seven bundled examples', () => {
    const missing = EXAMPLE_OP_TYPES.filter((opType) => findModuleExplanation(opType) === null);
    expect(missing).toEqual([]);
  });

  it('falls back to a generic suffix entry for unknown custom variants only', () => {
    expect(findModuleExplanation('LlamaAttention')?.label).toContain('Attention');
    expect(findModuleExplanation('MyLayerNorm')?.label).toContain('LayerNorm');
    expect(findModuleExplanation('UnregisteredCustomOp')).toBeNull();
  });

  it('has valid fields and no conflicting normalized aliases', () => {
    const owners = new Map<string, string>();
    for (const entry of MODULE_EXPLANATION_ENTRIES) {
      expect(entry.label.length).toBeGreaterThan(0);
      expect(entry.summary.length).toBeGreaterThan(0);
      expect(entry.role.length).toBeGreaterThan(0);
      expect(entry.cues?.every((cue) => cue.length > 0) ?? true).toBe(true);
      for (const opType of entry.opTypes) {
        const key = normalized(opType);
        const previous = owners.get(key);
        expect(previous ?? entry.label).toBe(entry.label);
        owners.set(key, entry.label);
      }
    }
  });
});
