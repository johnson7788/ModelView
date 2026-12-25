import { beforeEach, describe, expect, it } from 'vitest';

import { useWorkspaceStore } from './workspaceStore';

describe('workspace store', () => {
  beforeEach(() => {
    useWorkspaceStore.getState().reset();
  });

  it('toggles one module without changing other expansions', () => {
    useWorkspaceStore.getState().toggleModule('a');
    useWorkspaceStore.getState().toggleModule('b');
    expect(useWorkspaceStore.getState().expandedModules).toEqual({ a: true, b: true });
    useWorkspaceStore.getState().toggleModule('a');
    expect(useWorkspaceStore.getState().expandedModules).toEqual({ a: false, b: true });
  });

  it('supports explicit expansion, expand-all, collapse-all, and reset', () => {
    const store = useWorkspaceStore.getState();
    store.setModuleExpanded('a', true);
    store.setExpandedModules({ a: true, b: true });
    expect(useWorkspaceStore.getState().expandedModules).toEqual({ a: true, b: true });
    store.expandAll(['a', 'b', 'c']);
    expect(useWorkspaceStore.getState().expandedModules).toEqual({ a: true, b: true, c: true });
    store.collapseAll();
    expect(useWorkspaceStore.getState().expandedModules).toEqual({});
    store.selectNode('op:1');
    expect(useWorkspaceStore.getState().selectedNodeId).toBe('op:1');
    store.reset();
    expect(useWorkspaceStore.getState()).toMatchObject({
      selectedNodeId: null,
      expandedModules: {},
    });
  });
});
