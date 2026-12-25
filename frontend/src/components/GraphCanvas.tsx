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
import { Expand, Layers, Maximize2, Minimize2, Scan, Shrink } from 'lucide-react';
import { useCallback, useEffect, useMemo } from 'react';

import { categoryMeta, CATEGORY_META } from '../lib/category';
import { indexNodes, moduleIds } from '../lib/graph';
import { DIFF_STATUS_COLOR, projectVisibleEdgeStatus, type DiffOverlay } from '../lib/modelDiff';
import { useFullscreenElement } from '../lib/useFullscreenElement';
import { useThemeStore } from '../stores/themeStore';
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
  diff?: DiffOverlay;
}

export function GraphCanvas({ ir, diff }: GraphCanvasProps) {
  const expandedModules = useWorkspaceStore((state) => state.expandedModules);
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const selectNode = useWorkspaceStore((state) => state.selectNode);
  const toggleModule = useWorkspaceStore((state) => state.toggleModule);
  const setExpandedModules = useWorkspaceStore((state) => state.setExpandedModules);
  const { fitView } = useReactFlow<ModelFlowNode, ModelFlowEdge>();
  const { ref: stageRef, isFullscreen, toggleFullscreen } = useFullscreenElement<HTMLDivElement>();

  const layouted = useMemo(() => layoutFlowGraph(ir, expandedModules), [ir, expandedModules]);
  const visibleEdgeDiff = useMemo(
    () => (diff ? projectVisibleEdgeStatus(ir, expandedModules, diff) : null),
    [diff, expandedModules, ir],
  );
  const [nodes, setNodes, onNodesChange] = useNodesState<ModelFlowNode>(layouted.nodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<ModelFlowEdge>(layouted.edges);
  const light = useThemeStore((state) => state.theme) === 'light';

  useEffect(() => {
    const currentSelection = useWorkspaceStore.getState().selectedNodeId;
    setNodes(
      layouted.nodes.map((node) => ({
        ...node,
        selected: node.id === currentSelection,
        data: { ...node.data, diff: diff?.nodeStatus[node.id] ?? 'unchanged' },
      })),
    );
    setEdges(
      layouted.edges.map((edge) => {
        const status = visibleEdgeDiff?.[edge.id] ?? 'unchanged';
        const withStatus = {
          ...edge,
          className: status === 'unchanged' ? edge.className : `is-diff-${status}`,
          data: { tensors: edge.data?.tensors ?? [], diff: status },
        };
        if (status === 'unchanged') {
          return withStatus;
        }
        const color = DIFF_STATUS_COLOR[status];
        const markerEnd =
          typeof edge.markerEnd === 'object' && edge.markerEnd
            ? { ...edge.markerEnd, color }
            : edge.markerEnd;
        return {
          ...withStatus,
          style: {
            ...edge.style,
            stroke: color,
            strokeWidth: 2.4,
            strokeDasharray: status === 'removed' ? '7 4' : undefined,
          },
          markerEnd,
        };
      }),
    );
  }, [diff, layouted, setNodes, setEdges, visibleEdgeDiff]);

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

  useEffect(() => {
    // Fullscreen changes the viewport dimensions; re-fit after layout settles
    // so the graph is not left off-center or tiny after entering/leaving.
    const timer = window.setTimeout(focusAll, 120);
    return () => window.clearTimeout(timer);
  }, [focusAll, isFullscreen]);

  const handleExpandAll = useCallback(() => {
    setExpandedModules(Object.fromEntries(moduleIds(ir).map((id) => [id, true])));
    window.setTimeout(focusAll, 120);
  }, [ir, setExpandedModules, focusAll]);

  const handleCollapseAll = useCallback(() => {
    setExpandedModules({});
    window.setTimeout(focusAll, 120);
  }, [setExpandedModules, focusAll]);

  return (
    <div
      className={`graph-stage${isFullscreen ? ' is-fullscreen' : ''}`}
      ref={stageRef}
      data-fullscreen={isFullscreen ? 'true' : 'false'}
    >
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
        <Background
          variant={BackgroundVariant.Dots}
          gap={24}
          size={1.15}
          color={light ? '#8fb1c9' : '#1e3a5e'}
        />
        <Controls position="bottom-left" showInteractive={false} />
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
          maskColor={light ? 'rgba(225, 239, 250, 0.66)' : 'rgba(4, 12, 27, 0.78)'}
          nodeColor={(node) => {
            const data = node.data as { node?: { category?: string } } | undefined;
            return categoryMeta(data?.node?.category ?? 'other').color;
          }}
          nodeStrokeColor="transparent"
          nodeBorderRadius={4}
          bgColor={light ? '#f5faff' : '#0a1628'}
        />
      </ReactFlow>

      <div className="graph-overlay graph-overlay--top">
        <div className="graph-title">
          <span className="graph-title__live" />
          <span className="graph-title__main">2D STRUCTURE</span>
          <span className="graph-title__divider">·</span>
          <span className="graph-title__sub">MODEL IR</span>
        </div>
        <div className="graph-tools">
          <button
            type="button"
            className="graph-tool"
            onClick={handleExpandAll}
            aria-label="展开全部模块"
            title="展开全部模块"
          >
            <Expand size={15} />
          </button>
          <button
            type="button"
            className="graph-tool"
            onClick={handleCollapseAll}
            aria-label="折叠全部模块"
            title="折叠全部模块"
          >
            <Shrink size={15} />
          </button>
          <button
            type="button"
            className="graph-tool"
            onClick={focusAll}
            aria-label="适应画布"
            title="适应画布"
          >
            <Scan size={15} />
          </button>
          <button
            type="button"
            className="graph-tool"
            onClick={() => void toggleFullscreen()}
            aria-label={isFullscreen ? '退出全屏，返回 2D 结构' : '全屏查看 2D 结构'}
            title={isFullscreen ? '退出全屏（Esc）' : '全屏查看 2D 结构'}
            aria-pressed={isFullscreen}
          >
            {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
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
          <Layers size={12} /> 双击模块展开
        </span>
      </div>
    </div>
  );
}
