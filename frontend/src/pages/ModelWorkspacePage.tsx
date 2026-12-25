import { ReactFlowProvider, useReactFlow } from '@xyflow/react';
import {
  ArrowLeft,
  Box,
  ChartNoAxesColumnIncreasing,
  CircleAlert,
  GitCompareArrows,
  LoaderCircle,
  Play,
  RefreshCw,
  TriangleAlert,
  Workflow,
} from 'lucide-react';
import { lazy, Suspense, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';

import { FlowAnimationPanel } from '../components/FlowAnimationPanel';
import { ArchitectureSourceBanner } from '../components/ArchitectureSourceBanner';
import { GraphCanvas } from '../components/GraphCanvas';
import { ModelOutline } from '../components/ModelOutline';
import { ModelStatsPanel } from '../components/ModelStatsPanel';
import { NodeInspector } from '../components/NodeInspector';
import { ModelInfoPanel, ModelLibraryPanel } from '../components/WorkspaceSidebar';
import { WorkspaceToolbar } from '../components/WorkspaceToolbar';
import { getModel, getModelIR, listModels, parseModel, toErrorMessage } from '../lib/api';
import { formatBytes, shortHash } from '../lib/format';
import { getAncestorIds, getExpansionToReveal, getVisibleNodeIds, indexNodes } from '../lib/graph';
import { defaultSelectionId } from '../lib/modelInsight';
import { useFlowPlayback } from '../lib/useFlowPlayback';
import type { WorkspaceView } from '../lib/workspacePersistence';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelRecord } from '../types/model';
import type { ModelFlowEdge, ModelFlowNode } from '../visualization/layouts/dagreLayout';

const AnalysisPanel = lazy(() =>
  import('../components/AnalysisPanel').then((module) => ({ default: module.AnalysisPanel })),
);
const TracePlaybackPanel = lazy(() =>
  import('../components/TracePlaybackPanel').then((module) => ({
    default: module.TracePlaybackPanel,
  })),
);
const ThreeStructureScene = lazy(() =>
  import('../components/ThreeStructureScene').then((module) => ({
    default: module.ThreeStructureScene,
  })),
);

function WorkspaceMessage({
  title,
  children,
  action,
}: {
  title: string;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <main className="nv-status-shell">
      <div className="nv-status-card">
        <span className="nv-kicker">
          <i />
          MODEL VIEW / WORKSPACE
        </span>
        <h1>{title}</h1>
        <div className="nv-status-card__copy">{children}</div>
        {action && <div className="nv-status-card__actions">{action}</div>}
      </div>
    </main>
  );
}

function PendingWorkspace({
  record,
  busy,
  onParse,
}: {
  record: ModelRecord;
  busy: boolean;
  onParse: () => void;
}) {
  const isFailed = record.parse_status === 'failed';
  const isParsing = record.parse_status === 'parsing';
  return (
    <main className="nv-status-shell">
      <div className="nv-status-card">
        <span className="nv-kicker">
          <i />
          MODEL WORKSPACE / {record.format.toUpperCase()}
        </span>
        <h1>
          {isFailed
            ? '这次解析没有完成。'
            : isParsing
              ? '正在搭建结构现场。'
              : '模型已到达，等待拆解。'}
        </h1>
        <p className="nv-status-card__name">
          {record.name} <span>{record.version}</span>
        </p>
        <div className={`nv-status-panel ${isFailed ? 'is-failed' : ''}`}>
          {isFailed ? (
            <CircleAlert size={19} />
          ) : isParsing ? (
            <LoaderCircle size={19} className="spin" />
          ) : (
            <Box size={19} />
          )}
          <div>
            <strong>
              {isFailed
                ? (record.parse_error?.code ?? 'PARSE_FAILED')
                : isParsing
                  ? 'PARSING · 正在写入 Model IR'
                  : 'UPLOADED · 等待开始解析'}
            </strong>
            <span>
              {isFailed
                ? (record.parse_error?.message ?? '模型解析失败，请重试。')
                : isParsing
                  ? '正在独立子进程中解析 ONNX 图并写入统一 Model IR。'
                  : '文件已上传，点击开始解析以生成结构。'}
            </span>
          </div>
        </div>
        {isParsing && <div className="nv-status-progress" aria-label="解析进度指示" />}
        <div className="nv-status-card__actions">
          {isFailed || record.parse_status === 'uploaded' ? (
            <button
              type="button"
              className="nv-button nv-button--primary"
              onClick={onParse}
              disabled={busy}
            >
              {busy ? <LoaderCircle size={16} className="spin" /> : <RefreshCw size={16} />}
              {isFailed ? '重新解析' : '开始解析'}
            </button>
          ) : null}
          <Link to="/library" className="nv-button nv-button--ghost">
            <ArrowLeft size={15} /> 返回模型库
          </Link>
        </div>
        <p className="nv-status-card__meta">
          {record.original_filename} · {formatBytes(record.file_size)} · #{shortHash(record.sha256)}
        </p>
      </div>
    </main>
  );
}

type ViewMode = WorkspaceView;

interface WorkspaceExplorerProps {
  record: ModelRecord;
  ir: ModelIR;
}

function WorkspaceExplorer({ record, ir }: WorkspaceExplorerProps) {
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const expandedModules = useWorkspaceStore((state) => state.expandedModules);
  const selectNode = useWorkspaceStore((state) => state.selectNode);
  const toggleModule = useWorkspaceStore((state) => state.toggleModule);
  const setExpandedModules = useWorkspaceStore((state) => state.setExpandedModules);
  const [searchParams] = useSearchParams();
  const searchQuery = searchParams.get('q') ?? '';
  const { fitView } = useReactFlow<ModelFlowNode, ModelFlowEdge>();
  const [viewMode, setViewMode] = useState<ViewMode>(() =>
    ir.nodes.some((node) => node.kind === 'module') ? '3d' : '2d',
  );
  const [focusRequest, setFocusRequest] = useState<{ nodeId: string; nonce: number } | null>(null);
  const [versions, setVersions] = useState<ModelRecord[]>([]);
  const navigate = useNavigate();
  const playback = useFlowPlayback(ir);

  useEffect(() => {
    let active = true;
    void listModels()
      .then((response) => {
        if (active) setVersions(response.items.filter((item) => item.name === record.name));
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [record.name]);

  const selectedNode = useMemo(
    () => ir.nodes.find((node) => node.id === selectedNodeId) ?? null,
    [ir, selectedNodeId],
  );

  // Seed the reference-style page with a meaningful module and its location.
  useEffect(() => {
    const state = useWorkspaceStore.getState();
    if (state.selectedNodeId) return;
    const defaultId = defaultSelectionId(ir);
    if (!defaultId) return;
    const byId = indexNodes(ir);
    const defaultNode = byId.get(defaultId);
    if (!defaultNode) return;
    const ancestors = getAncestorIds(defaultNode, byId);
    state.setExpandedModules(Object.fromEntries(ancestors.map((id) => [id, true])));
    state.selectNode(defaultId);
  }, [ir]);

  const focusNode = useCallback(
    (nodeId: string, reveal = true) => {
      const byId = indexNodes(ir);
      if (reveal) {
        const current = useWorkspaceStore.getState().expandedModules;
        const next = getExpansionToReveal(nodeId, byId, current);
        setExpandedModules(next);
      }
      selectNode(nodeId);
      setViewMode('2d');
      setFocusRequest({ nodeId, nonce: Date.now() });
    },
    [ir, selectNode, setExpandedModules],
  );

  useEffect(() => {
    if (!focusRequest) return;
    const timer = window.setTimeout(() => {
      void fitView({
        nodes: [{ id: focusRequest.nodeId }],
        padding: 0.32,
        maxZoom: 1.12,
        duration: 360,
      });
    }, 130);
    return () => window.clearTimeout(timer);
  }, [focusRequest, fitView]);

  function show2D() {
    setViewMode('2d');
    if (!selectedNodeId) return;
    const visible = getVisibleNodeIds(ir, expandedModules);
    if (visible.has(selectedNodeId)) focusNode(selectedNodeId, false);
  }

  return (
    <main className="nv-studio-page">
      <div className="nv-studio-layout">
        <aside className="nv-sidebar">
          <ModelLibraryPanel currentModelId={ir.model_id} />
          <ModelInfoPanel
            ir={ir}
            onShowDetails={show2D}
            versions={versions}
            onVersionChange={(nextId) => navigate(`/models/${nextId}`)}
            artifacts={record.artifacts}
          />
          <section className="nv-panel tree-panel" aria-label="结构分析">
            <div className="nv-tabs nv-tabs--sidebar" role="tablist" aria-label="结构分析视图">
              <button type="button" role="tab" aria-selected="true" className="is-active">
                <ChartNoAxesColumnIncreasing size={14} />
                结构分析
              </button>
              <button
                type="button"
                role="tab"
                aria-selected="false"
                disabled
                title="Tensor 分析将在后续版本开放"
              >
                <Box size={14} />
                Tensor 分析
              </button>
              <button
                type="button"
                role="tab"
                aria-selected="false"
                title="用此模型作为左侧开始对比"
                onClick={() => navigate(`/compare?left=${encodeURIComponent(ir.model_id)}`)}
              >
                <GitCompareArrows size={14} />
                对比分析
              </button>
            </div>
            <ModelOutline
              key={`outline-${searchQuery}`}
              ir={ir}
              initialQuery={searchQuery}
              selectedNodeId={selectedNodeId}
              expanded={expandedModules}
              onFocusNode={focusNode}
              onToggleModule={toggleModule}
            />
          </section>
        </aside>

        <section className="nv-workarea">
          <div className="nv-top-row">
            <div className="nv-center-column">
              <div className="nv-view-topline">
                <div className="nv-view-tabs" role="tablist" aria-label="可视化模式">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === '2d'}
                    className={viewMode === '2d' ? 'is-active' : ''}
                    onClick={show2D}
                  >
                    <Workflow size={15} />
                    2D 结构图
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === '3d'}
                    className={viewMode === '3d' ? 'is-active' : ''}
                    onClick={() => setViewMode('3d')}
                  >
                    <Box size={15} />
                    3D 结构
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === 'trace'}
                    className={viewMode === 'trace' ? 'is-active' : ''}
                    disabled={ir.framework !== 'pytorch'}
                    title={
                      ir.format === 'architecture'
                        ? '配置推导图没有下载权重，不能执行真实 Trace'
                        : ir.framework === 'pytorch'
                          ? '真实 Trace · 动态演示'
                          : '真实前向 Trace 目前仅支持 PyTorch 模型'
                    }
                    onClick={() => setViewMode('trace')}
                  >
                    <Play size={14} />
                    动态演示
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={viewMode === 'analysis'}
                    className={viewMode === 'analysis' ? 'is-active' : ''}
                    title="参数、FLOPs、激活值、Attention 热力图与报告"
                    onClick={() => setViewMode('analysis')}
                  >
                    <ChartNoAxesColumnIncreasing size={15} />
                    计算分析
                  </button>
                </div>
                <WorkspaceToolbar ir={ir} viewMode={viewMode} onViewModeChange={setViewMode} />
              </div>
              <ArchitectureSourceBanner ir={ir} />

              <div className="nv-panel structure-card">
                <Suspense fallback={<div className="nv-panel-loading">正在加载视图模块…</div>}>
                  {viewMode === 'analysis' ? (
                    <AnalysisPanel ir={ir} onOpenTrace={() => setViewMode('trace')} />
                  ) : viewMode === 'trace' ? (
                    <TracePlaybackPanel ir={ir} />
                  ) : viewMode === '3d' ? (
                    <ThreeStructureScene ir={ir} playback={playback} />
                  ) : (
                    <div className="structure-card__graph">
                      <GraphCanvas ir={ir} />
                    </div>
                  )}
                </Suspense>
              </div>
            </div>

            <NodeInspector
              ir={ir}
              node={selectedNode}
              onSelect={focusNode}
              onClose={() => selectNode(null)}
            />
          </div>

          <div className="nv-bottom-row">
            <FlowAnimationPanel playback={playback} onSelectNode={selectNode} />
            <ModelStatsPanel ir={ir} />
          </div>
        </section>
      </div>
    </main>
  );
}

function WorkspaceLoader({ modelId }: { modelId: string }) {
  const [record, setRecord] = useState<ModelRecord | null>(null);
  const [ir, setIr] = useState<ModelIR | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busyParse, setBusyParse] = useState(false);

  const load = useCallback(
    async (showSpinner = false) => {
      if (showSpinner) setLoading(true);
      try {
        const nextRecord = await getModel(modelId);
        setRecord(nextRecord);
        setError(null);
        if (nextRecord.parse_status === 'parsed') {
          const nextIr = await getModelIR(modelId);
          setIr(nextIr);
        } else {
          setIr(null);
        }
      } catch (caught) {
        setError(toErrorMessage(caught));
        setIr(null);
      } finally {
        setLoading(false);
      }
    },
    [modelId],
  );

  useEffect(() => {
    useWorkspaceStore.getState().reset();
    // Loading a model is an external-system synchronization.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
  }, [load, modelId]);

  const shouldPoll = record?.parse_status === 'parsing' || record?.parse_status === 'uploaded';
  useEffect(() => {
    if (!shouldPoll) return;
    const timer = window.setInterval(() => {
      void load();
    }, 800);
    return () => window.clearInterval(timer);
  }, [shouldPoll, load]);

  async function handleParse() {
    setBusyParse(true);
    try {
      await parseModel(modelId);
      await load();
    } catch (caught) {
      setError(toErrorMessage(caught));
    } finally {
      setBusyParse(false);
    }
  }

  if (loading && !record) {
    return (
      <main className="nv-loader-page">
        <LoaderCircle size={24} className="spin" />
        <span>正在读取模型结构…</span>
        <small>MODELVIEW STUDIO / LOCAL WORKSPACE</small>
      </main>
    );
  }

  if (error && !record) {
    return (
      <WorkspaceMessage
        title="无法打开这个模型。"
        action={
          <>
            <button
              type="button"
              className="nv-button nv-button--primary"
              onClick={() => void load(true)}
            >
              <RefreshCw size={15} /> 重试
            </button>
            <Link to="/library" className="nv-button nv-button--ghost">
              <ArrowLeft size={15} /> 返回模型库
            </Link>
          </>
        }
      >
        <p>{error}</p>
      </WorkspaceMessage>
    );
  }

  if (!record) {
    return (
      <WorkspaceMessage title="找不到这个模型。">
        <p>它可能已被删除，或链接中的模型 ID 不正确。</p>
        <Link to="/library" className="nv-button nv-button--primary">
          <ArrowLeft size={15} /> 返回模型库
        </Link>
      </WorkspaceMessage>
    );
  }

  if (record.parse_status === 'parsed' && !ir && error) {
    return (
      <WorkspaceMessage
        title="无法读取模型结构。"
        action={
          <>
            <button
              type="button"
              className="nv-button nv-button--primary"
              onClick={() => void load(true)}
            >
              <RefreshCw size={15} /> 重试
            </button>
            <Link to="/library" className="nv-button nv-button--ghost">
              <ArrowLeft size={15} /> 返回模型库
            </Link>
          </>
        }
      >
        <p>{error}</p>
      </WorkspaceMessage>
    );
  }

  if (record.parse_status === 'parsed' && !ir) {
    return (
      <main className="nv-loader-page">
        <LoaderCircle size={24} className="spin" />
        <span>正在读取模型结构…</span>
        <small>MODELVIEW STUDIO / LOCAL WORKSPACE</small>
      </main>
    );
  }

  if (record.parse_status !== 'parsed' || !ir) {
    return (
      <>
        {error && (
          <div className="nv-error-strip" role="alert">
            <TriangleAlert size={15} /> {error}
          </div>
        )}
        <PendingWorkspace record={record} busy={busyParse} onParse={() => void handleParse()} />
      </>
    );
  }

  return (
    <ReactFlowProvider>
      <WorkspaceExplorer key={ir.model_id} record={record} ir={ir} />
    </ReactFlowProvider>
  );
}

export function ModelWorkspacePage() {
  const { modelId } = useParams<{ modelId: string }>();
  if (!modelId) {
    return (
      <WorkspaceMessage title="没有指定模型。">
        <p>请从模型库选择一个已解析的模型。</p>
        <Link to="/library" className="nv-button nv-button--primary">
          返回模型库
        </Link>
      </WorkspaceMessage>
    );
  }
  return <WorkspaceLoader key={modelId} modelId={modelId} />;
}
