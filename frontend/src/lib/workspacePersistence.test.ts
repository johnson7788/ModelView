import { describe, expect, it } from 'vitest';

import type { ModelIR } from '../types/model';
import {
  createWorkspaceSnapshot,
  planWorkspaceRestore,
  type WorkspaceSnapshot,
} from './workspacePersistence';

function makeIr(): ModelIR {
  return {
    schema_version: '1.0',
    model_id: 'm1',
    name: 'Saved model',
    framework: 'pytorch',
    format: 'pytorch',
    version: 'v1',
    nodes: [
      {
        id: 'mod',
        name: 'mod',
        op_type: 'Block',
        category: 'block',
        kind: 'module',
        parent_id: null,
        children: ['leaf'],
        inputs: [],
        outputs: [],
        attributes: {},
        parameters: null,
        io_role: null,
        metadata: {},
      },
      {
        id: 'leaf',
        name: 'leaf',
        op_type: 'Linear',
        category: 'linear',
        kind: 'op',
        parent_id: 'mod',
        children: [],
        inputs: [],
        outputs: [],
        attributes: {},
        parameters: null,
        io_role: null,
        metadata: {},
      },
    ],
    edges: [],
    inputs: [],
    outputs: [],
    parameters: [],
    summary: {
      node_count: 1,
      module_count: 1,
      edge_count: 0,
      parameter_count: 0,
      total_parameters: 0,
      input_count: 0,
      output_count: 0,
    },
    metadata: {},
  };
}

describe('workspace persistence', () => {
  it('stores model version, view, layout expansion and selection, filtering invalid ids', () => {
    const snapshot = createWorkspaceSnapshot(
      makeIr(),
      {
        view: '3d',
        selectedNodeId: 'leaf',
        expandedModules: { mod: true, missing: true, leaf: true },
      },
      new Date('2026-12-24T08:00:00.000Z'),
    );
    expect(snapshot.model).toEqual({
      id: 'm1',
      name: 'Saved model',
      version: 'v1',
      framework: 'pytorch',
    });
    expect(snapshot.view).toBe('3d');
    expect(snapshot.layout.expanded_modules).toEqual({ mod: true });
    expect(snapshot.selected_node_id).toBe('leaf');

    const restored = planWorkspaceRestore(snapshot, makeIr());
    expect(restored.ok).toBe(true);
    expect(restored.view).toBe('3d');
    expect(restored.expandedModules).toEqual({ mod: true });
    expect(restored.selectedNodeId).toBe('leaf');
  });

  it('rejects a snapshot from another model version and filters removed state', () => {
    const snapshot = createWorkspaceSnapshot(makeIr(), {
      view: '3d',
      selectedNodeId: 'leaf',
      expandedModules: { mod: true },
    });
    const otherVersion: ModelIR = { ...makeIr(), version: 'v2' };
    const mismatch = planWorkspaceRestore(snapshot, otherVersion);
    expect(mismatch.ok).toBe(false);
    expect(mismatch.error).toContain('v1');

    const modified: WorkspaceSnapshot = {
      ...snapshot,
      selected_node_id: 'gone',
      layout: { expanded_modules: { mod: true, gone: true } },
    };
    const restored = planWorkspaceRestore(modified, makeIr());
    expect(restored.ok).toBe(true);
    expect(restored.selectedNodeId).toBe(null);
    expect(restored.expandedModules).toEqual({ mod: true });
    expect(restored.droppedExpanded).toBe(1);
  });
});
