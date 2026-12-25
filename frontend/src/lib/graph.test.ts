import { describe, expect, it } from 'vitest';

import { makeFixtureIR } from '../test/irFixtures';
import {
  buildVisibleEdges,
  getExpansionToReveal,
  getVisibleNodeIds,
  indexNodes,
  searchModelNodes,
  visibleRepresentative,
} from './graph';

describe('visibility and edge remapping', () => {
  const ir = makeFixtureIR();
  const byId = indexNodes(ir);

  it('replaces all nested descendants with the collapsed root module', () => {
    const visible = getVisibleNodeIds(ir, {}, byId);
    expect([...visible].sort()).toEqual(['io:in', 'io:out', 'module:block', 'op:d']);
    const edges = buildVisibleEdges(ir, {}, byId);
    expect(edges.map((edge) => `${edge.source}->${edge.target}`)).toEqual([
      'io:in->module:block',
      'module:block->op:d',
      'op:d->io:out',
    ]);
    expect(edges[0].tensors).toEqual(['x']);
  });

  it('shows immediate block children while keeping the nested attention collapsed', () => {
    const visible = getVisibleNodeIds(ir, { 'module:block': true }, byId);
    expect([...visible].sort()).toEqual(['io:in', 'io:out', 'module:attn', 'op:c', 'op:d']);
    const edges = buildVisibleEdges(ir, { 'module:block': true }, byId);
    expect(edges.map((edge) => `${edge.source}->${edge.target}`)).toEqual([
      'io:in->module:attn',
      'module:attn->op:c',
      'op:c->op:d',
      'op:d->io:out',
    ]);
  });

  it('uses leaf-level edges when both ancestor modules are expanded', () => {
    const expanded = { 'module:block': true, 'module:attn': true };
    const visible = getVisibleNodeIds(ir, expanded, byId);
    expect([...visible].sort()).toEqual(['io:in', 'io:out', 'op:a', 'op:b', 'op:c', 'op:d']);
    const edges = buildVisibleEdges(ir, expanded, byId);
    expect(edges.map((edge) => `${edge.source}->${edge.target}`)).toEqual([
      'io:in->op:a',
      'op:a->op:b',
      'op:b->op:c',
      'op:c->op:d',
      'op:d->io:out',
    ]);
  });

  it('does not reveal an expanded child while its parent block is collapsed', () => {
    const visible = getVisibleNodeIds(ir, { 'module:attn': true }, byId);
    expect([...visible].sort()).toEqual(['io:in', 'io:out', 'module:block', 'op:d']);
    expect(visibleRepresentative('op:a', byId, { 'module:attn': true })).toBe('module:block');
  });

  it('deduplicates multiple tensor edges between the same visible endpoints', () => {
    const duplicated = makeFixtureIR();
    duplicated.edges.push({
      id: 'duplicate',
      source: 'op:a',
      target: 'op:b',
      tensor: 'qk-aux',
      source_port: 0,
      target_port: 0,
    });
    const expanded = { 'module:block': true, 'module:attn': true };
    const edges = buildVisibleEdges(duplicated, expanded, indexNodes(duplicated));
    const ab = edges.filter((edge) => edge.source === 'op:a' && edge.target === 'op:b');
    expect(ab).toHaveLength(1);
    expect(ab[0].tensors).toEqual(['qk', 'qk-aux']);
  });

  it('computes the ancestor expansion path needed to reveal a node', () => {
    expect(getExpansionToReveal('op:b', byId, {})).toEqual({
      'module:block': true,
      'module:attn': true,
    });
    expect(getExpansionToReveal('module:attn', byId, {})).toEqual({
      'module:block': true,
      'module:attn': false,
    });
    expect(getExpansionToReveal('op:d', byId, { retain: true })).toEqual({ retain: true });
    expect(getExpansionToReveal('missing', byId, { retain: true })).toEqual({ retain: true });
  });
});

describe('node search', () => {
  const ir = makeFixtureIR();

  it('matches names and op types case-insensitively and ranks name matches first', () => {
    expect(searchModelNodes(ir, '').length).toBe(0);
    expect(searchModelNodes(ir, '  softmax ').map((node) => node.id)).toEqual(['op:b']);
    const matmuls = searchModelNodes(ir, 'matmul').map((node) => node.id);
    expect(matmuls).toEqual(expect.arrayContaining(['op:a', 'op:c', 'op:d']));
    expect(matmuls[0]).toBe('op:a');
  });

  it('matches by category and requires every search term', () => {
    expect(searchModelNodes(ir, 'attention').map((node) => node.id)).toContain('module:attn');
    expect(searchModelNodes(ir, 'block module').map((node) => node.id)).toContain('module:block');
    expect(searchModelNodes(ir, 'softmax matmul')).toEqual([]);
  });
});
