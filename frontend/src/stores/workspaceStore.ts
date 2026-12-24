import { create } from 'zustand';

interface WorkspaceState {
  selectedNodeId: string | null;
  expandedModules: Record<string, boolean>;
  selectNode: (nodeId: string | null) => void;
  toggleModule: (moduleId: string) => void;
  setModuleExpanded: (moduleId: string, expanded: boolean) => void;
  setExpandedModules: (expanded: Record<string, boolean>) => void;
  expandAll: (moduleIds: string[]) => void;
  collapseAll: () => void;
  reset: () => void;
}

export const useWorkspaceStore = create<WorkspaceState>()((set) => ({
  selectedNodeId: null,
  expandedModules: {},
  selectNode: (selectedNodeId) => set({ selectedNodeId }),
  toggleModule: (moduleId) =>
    set((state) => ({
      expandedModules: {
        ...state.expandedModules,
        [moduleId]: !state.expandedModules[moduleId],
      },
    })),
  setModuleExpanded: (moduleId, expanded) =>
    set((state) => ({
      expandedModules: { ...state.expandedModules, [moduleId]: expanded },
    })),
  setExpandedModules: (expandedModules) => set({ expandedModules }),
  expandAll: (moduleIds) =>
    set(() => ({
      expandedModules: Object.fromEntries(moduleIds.map((id) => [id, true])),
    })),
  collapseAll: () => set({ expandedModules: {} }),
  reset: () => set({ selectedNodeId: null, expandedModules: {} }),
}));
