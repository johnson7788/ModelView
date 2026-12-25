import { formatShape } from './format';
import { indexNodes } from './graph';
import type { ModelIR, ModelNode, TensorSpec } from '../types/model';

function orderOfNode(
  node: ModelNode,
  byId: Map<string, ModelNode>,
  memo: Map<string, number>,
): number {
  const cached = memo.get(node.id);
  if (cached !== undefined) return cached;
  let order: number;
  if (node.kind === 'op') {
    order =
      typeof node.metadata.onnx_index === 'number'
        ? node.metadata.onnx_index
        : typeof node.metadata.order_index === 'number'
          ? node.metadata.order_index
          : 1_000_000;
  } else if (node.kind === 'io') {
    order = node.io_role === 'input' ? -1 : 1_000_000_000;
  } else {
    const childOrders = node.children
      .map((id) => {
        const child = byId.get(id);
        return child ? orderOfNode(child, byId, memo) : 1_000_000;
      })
      .filter(Number.isFinite);
    order = childOrders.length
      ? Math.min(...childOrders)
      : typeof node.metadata.order_index === 'number'
        ? node.metadata.order_index
        : 1_000_000;
  }
  memo.set(node.id, order);
  return order;
}

export function nodeOrderMap(ir: ModelIR): Map<string, number> {
  const byId = indexNodes(ir);
  const memo = new Map<string, number>();
  for (const node of ir.nodes) orderOfNode(node, byId, memo);
  return memo;
}

export function orderedTopLevelNodes(ir: ModelIR): ModelNode[] {
  const order = nodeOrderMap(ir);
  return ir.nodes
    .filter((node) => node.parent_id === null)
    .sort((a, b) => (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0));
}

export function orderedChildren(ir: ModelIR, parent: ModelNode): ModelNode[] {
  const byId = indexNodes(ir);
  const order = nodeOrderMap(ir);
  return parent.children
    .map((id) => byId.get(id))
    .filter((node): node is ModelNode => Boolean(node))
    .sort((a, b) => (order.get(a.id) ?? 0) - (order.get(b.id) ?? 0));
}

export function defaultSelectionId(ir: ModelIR): string | null {
  return (
    ir.nodes.find((node) => node.kind === 'module' && node.category === 'attention')?.id ??
    ir.nodes.find((node) => node.kind === 'module')?.id ??
    ir.nodes.find((node) => node.kind === 'op')?.id ??
    null
  );
}

export type FlowTone = 'input' | 'embedding' | 'block' | 'head' | 'output' | 'other';

export interface FlowStep {
  id: string;
  label: string;
  sublabel: string;
  tone: FlowTone;
  targetId: string;
}

function isHeadLike(node: ModelNode): boolean {
  const name = node.name.toLowerCase();
  return (
    name.includes('head') ||
    name.includes('classifier') ||
    name.includes('prediction') ||
    name.includes('output projection') ||
    name.includes('logits')
  );
}

function baseModuleName(name: string): string {
  return name.replace(/\s+\d+$/, '').trim();
}

function flowShape(shape: TensorSpec['shape']): string {
  const rendered = formatShape(shape);
  return rendered.startsWith('[') ? `(${rendered.slice(1, -1)})` : rendered;
}

/**
 * Build a structural storyboard for the bottom flow animation. It is derived
 * from the IR only and explicitly does not claim to be a real forward trace.
 */
export function buildFlowSteps(ir: ModelIR): FlowStep[] {
  const byId = indexNodes(ir);
  const top = orderedTopLevelNodes(ir);
  const steps: FlowStep[] = [];

  const inputs = top.filter((node) => node.kind === 'io' && node.io_role === 'input');
  for (const input of inputs) {
    steps.push({
      id: `input:${input.id}`,
      label: inputs.length > 1 ? input.name : 'Input',
      sublabel: flowShape(input.outputs[0]?.shape ?? null),
      tone: 'input',
      targetId: input.id,
    });
  }

  const middle = top.filter((node) => node.kind !== 'io');
  let index = 0;
  while (index < middle.length) {
    const node = middle[index];
    if (node.kind === 'module') {
      const base = baseModuleName(node.name);
      let end = index + 1;
      while (
        end < middle.length &&
        middle[end].kind === 'module' &&
        baseModuleName(middle[end].name) === base
      ) {
        end += 1;
      }
      const count = end - index;
      const label = count > 1 && /[a-z]$/i.test(base) ? `${base}s` : base;
      steps.push({
        id: `module-group:${node.id}`,
        label,
        sublabel: count > 1 ? `×${count}` : `${node.children.length} 节点`,
        tone: 'block',
        targetId: node.id,
      });
      index = end;
      continue;
    }
    const label =
      node.category === 'embedding'
        ? 'Embedding'
        : isHeadLike(node)
          ? node.name || 'Prediction head'
          : node.name;
    steps.push({
      id: node.id,
      label,
      sublabel: flowShape(node.outputs[0]?.shape ?? null),
      tone: node.category === 'embedding' ? 'embedding' : isHeadLike(node) ? 'head' : 'other',
      targetId: node.id,
    });
    index += 1;
  }

  const outputs = top.filter((node) => node.kind === 'io' && node.io_role === 'output');
  for (const output of outputs) {
    steps.push({
      id: `output:${output.id}`,
      label: outputs.length > 1 ? output.name : 'Output',
      sublabel: flowShape(output.inputs[0]?.shape ?? null),
      tone: 'output',
      targetId: output.id,
    });
  }

  // Avoid duplicates if a graph directly connects an input to an output.
  const seen = new Set<string>();
  return steps.filter((step) => {
    if (seen.has(step.id)) return false;
    seen.add(step.id);
    return byId.has(step.targetId);
  });
}

const PARAMETER_COLORS = ['#45c7ff', '#54d8a3', '#9b7bff', '#f5b15a', '#e283f3', '#78c4ff'];

export interface ParameterSlice {
  id: string;
  label: string;
  count: number;
  percent: number;
  color: string;
}

/** Attribute every weight to the top-level block/op that consumes it. */
export function parameterDistribution(ir: ModelIR): ParameterSlice[] {
  const byId = indexNodes(ir);
  const groups = new Map<string, { label: string; count: number }>();
  for (const parameter of ir.parameters) {
    let owner: ModelNode | undefined;
    for (const consumerId of parameter.consumers) {
      let node = byId.get(consumerId);
      while (node?.parent_id) node = byId.get(node.parent_id);
      if (node) {
        owner = node;
        break;
      }
    }
    if (!owner) continue;
    let label = owner.name;
    if (owner.kind !== 'module' && owner.category === 'embedding') label = 'Embedding';
    const existing = groups.get(owner.id) ?? { label, count: 0 };
    existing.count += parameter.count;
    groups.set(owner.id, existing);
  }

  const total = [...groups.values()].reduce((sum, group) => sum + group.count, 0);
  return [...groups.entries()]
    .sort((a, b) => b[1].count - a[1].count || a[0].localeCompare(b[0]))
    .map(([id, group], index) => ({
      id,
      label: group.label,
      count: group.count,
      percent: total > 0 ? (group.count / total) * 100 : 0,
      color: PARAMETER_COLORS[index % PARAMETER_COLORS.length],
    }));
}
