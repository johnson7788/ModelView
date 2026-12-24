import {
  Background,
  BackgroundVariant,
  Controls,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type NodeTypes,
} from '@xyflow/react';
import { Expand, Layers, Maximize2, Shrink } from 'lucide-react';
import { useCallback, useEffect, useMemo } from 'react';

import { categoryMeta, CATEGORY_META } from '../lib/category';
import { indexNodes, moduleIds } from '../lib/graph';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR } from '../types/model';
import {
  layoutFlowGraph,
  type ModelFlowEdge,
  type ModelFlowNode,
} from '../visualization/layouts/dagreLayout';
import { ModelNodeView } from './ModelNodeView';

const nodeTypes: NodeTypes = { model: ModelNodeView };

const LEGEND_CATEGORIES = [
  'block',
  'linear',
  'normalization',
  'activation',
  'attention',
  'ffn',
  'shape',
];

interface GraphCanvasProps {
  ir: ModelIR;
}

export function GraphCanvas({ ir }: GraphCanvasProps) {
  const expandedModules = useWorkspaceStore((state) => state.expandedModules);
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const selectNode = useWorkspaceStore((state) => state.selectNode);
  const toggleModule = useWorkspaceStore((state) => state.toggleModule);
  const setExpandedModules = useWorkspaceStore((state) => state.setExpandedModules);
  const { fitView } = useReactFlow<ModelFlowNode, ModelFlowEdge>();

  const layouted = useMemo(() => layoutFlowGraph(ir, expandedModules), [ir, expandedModules]);
  const [nodes, setNodes, onNodesChange] = useNodesState<ModelFlowNode>(layouted.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<ModelFlowEdge>(layouted.edges);

  useEffect(() => {
    const currentSelection = useWorkspaceStore.getState().selectedNodeId;
    setNodes(
      layouted.nodes.map((node) => ({
        ...node,
        selected: node.id === currentSelection,
      })),
    );
    setEdges(layouted.edges);
  }, [layouted, setNodes, setEdges]);

  useEffect(() => {
    setNodes((current) =>
      current.map((node) =>
        Boolean(node.selected) === (node.id === selectedNodeId)
          ? node
          : { ...node, selected: node.id === selectedNodeId },
      ),
    );
  }, [selectedNodeId, setNodes]);

  const focusAll = useCallback(() => {
    void fitView({ padding: 0.14, maxZoom: 0.95, duration: 320 });
  }, [fitView]);

  const handleExpandAll = useCallback(() => {
    setExpandedModules(Object.fromEntries(moduleIds(ir).map((id) => [id, true])));
    window.setTimeout(focusAll, 120);
  }, [ir, setExpandedModules, focusAll]);

  const handleCollapseAll = useCallback(() => {
    setExpandedModules({});
    window.setTimeout(focusAll, 120);
  }, [setExpandedModules, focusAll]);

  return (
    <div className="graph-stage">
      <ReactFlow<ModelFlowNode, ModelFlowEdge>
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onNodeClick={(_, node) => {
          selectNode(node.id);
        }}
        onNodeDoubleClick={(_, node) => {
          if (node.data.node.kind === 'module') {
            selectNode(node.id);
            toggleModule(node.id);
          }
        }}
        onPaneClick={() => selectNode(null)}
        onEdgeClick={(_, edge) => {
          const byId = indexNodes(ir);
          const source = byId.get(edge.source);
          const target = byId.get(edge.target);
          if (source && target) {
            selectNode(target.id);
          }
        }}
        nodesConnectable={false}
        deleteKeyCode={null}
        minZoom={0.16}
        maxZoom={1.9}
        fitView
        fitViewOptions={{ padding: 0.16, maxZoom: 0.92 }}
        panOnScroll
        zoomOnDoubleClick={false}
      >
        <Background variant={BackgroundVariant.Dots} gap={24} size={1.15} color="#2d3b34" />
        <Controls position="bottom-left" showInteractive={false} />
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
          maskColor="rgba(4, 8, 6, 0.72)"
          nodeColor={(node) => {
            const data = node.data as { node?: { category?: string } } | undefined;
            return categoryMeta(data?.node?.category ?? 'other').color;
          }}
          nodeStrokeColor="transparent"
          nodeBorderRadius={3}
          bgColor="#0d1310"
        />
      </ReactFlow>

      <div className="graph-overlay graph-overlay--top">
        <div className="graph-title">
          <span className="graph-title__live" />
          <span className="graph-title__main">2D STRUCTURE</span>
          <span className="graph-title__divider">/</span>
          <span className="graph-title__sub">MODEL IR · SCHEMA 0.1</span>
        </div>
        <div className="graph-tools">
          <button
            type="button"
            className="graph-tool"
            onClick={handleExpandAll}
            title="展开全部推断模块"
          >
            <Expand size={14} /> 展开模块
          </button>
          <button
            type="button"
            className="graph-tool"
            onClick={handleCollapseAll}
            title="折叠全部模块"
          >
            <Shrink size={14} /> 折叠
          </button>
          <span className="graph-tool__rule" />
          <button
            type="button"
            className="graph-tool"
            onClick={focusAll}
            title="让完整结构适应画布"
          >
            <Maximize2 size={14} /> 适应画布
          </button>
        </div>
      </div>

      <div className="graph-legend" aria-label="节点类别图例">
        {LEGEND_CATEGORIES.map((category) => (
          <span key={category} className="graph-legend__item">
            <i style={{ backgroundColor: CATEGORY_META[category].color }} />
            {CATEGORY_META[category].label}
          </span>
        ))}
        <span className="graph-legend__hint">
          <Layers size={12} /> 双击模块进入 · 滚轮缩放
        </span>
      </div>

      <span className="graph-corner graph-corner--tl" aria-hidden="true" />
      <span className="graph-corner graph-corner--br" aria-hidden="true" />
      <span className="graph-coordinate" aria-hidden="true">
        X01 / Y01 / Z—
      </span>
    </div>
  );
}
