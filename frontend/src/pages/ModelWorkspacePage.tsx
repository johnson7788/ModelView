import { ReactFlowProvider, useReactFlow } from '@xyflow/react';
import { ArrowLeft, CircleAlert, LoaderCircle, RefreshCw, TriangleAlert } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { Link, useParams } from 'react-router-dom';

import { GraphCanvas } from '../components/GraphCanvas';
import { ModelOutline } from '../components/ModelOutline';
import { NodeInspector } from '../components/NodeInspector';
import { getModel, getModelIR, parseModel, toErrorMessage } from '../lib/api';
import { formatBytes, formatCompactNumber, shortHash } from '../lib/format';
import { getExpansionToReveal, indexNodes } from '../lib/graph';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelRecord } from '../types/model';
import type { ModelFlowEdge, ModelFlowNode } from '../visualization/layouts/dagreLayout';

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
    <main className="workspace-message-shell">
      <div className="workspace-message">
        <span className="eyebrow eyebrow--tight">
          <span className="eyebrow__index">✕</span>
          WORKSPACE / UNAVAILABLE
        </span>
        <h1>{title}</h1>
        <div className="workspace-message__copy">{children}</div>
        {action && <div className="workspace-message__actions">{action}</div>}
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
    <main className="pending-shell">
      <div className="pending-card">
        <div className="eyebrow">
          <span className="eyebrow__index">02</span>
          MODEL WORKSPACE / {record.version}
          <span className="eyebrow__rule" />
          {record.format.toUpperCase()}
        </div>
        <h1>
          {isFailed
            ? '这次解析没有完成。'
            : isParsing
              ? '正在搭建结构现场。'
              : '模型已到达，等待拆解。'}
        </h1>
        <p className="pending-card__name">{record.name}</p>
        <div className="pending-status">
          {isFailed ? (
            <CircleAlert size={18} />
          ) : isParsing ? (
            <LoaderCircle size={18} className="spin" />
          ) : (
            <span className="status-dot status-dot--lime" />
          )}
          <div>
            <strong>
              {isFailed
                ? (record.parse_error?.code ?? 'PARSE_FAILED')
                : isParsing
                  ? 'PARSING'
                  : 'UPLOADED'}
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
        {isParsing && <div className="pending-progress" aria-label="解析进度指示" />}
        <div className="pending-card__actions">
          {isFailed || record.parse_status === 'uploaded' ? (
            <button
              type="button"
              className="button button--primary"
              onClick={onParse}
              disabled={busy}
            >
              {busy ? <LoaderCircle size={16} className="spin" /> : <RefreshCw size={16} />}
              {isFailed ? '重新解析' : '开始解析'}
            </button>
          ) : null}
          <Link to="/library" className="button button--ghost">
            <ArrowLeft size={15} /> 返回模型库
          </Link>
        </div>
        <p className="pending-card__meta">
          {record.original_filename} · {formatBytes(record.file_size)} · #{shortHash(record.sha256)}
        </p>
      </div>
    </main>
  );
}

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
  const { fitView } = useReactFlow<ModelFlowNode, ModelFlowEdge>();
  const [focusRequest, setFocusRequest] = useState<{ nodeId: string; nonce: number } | null>(null);

  const selectedNode = useMemo(
    () => ir.nodes.find((node) => node.id === selectedNodeId) ?? null,
    [ir, selectedNodeId],
  );

  const focusNode = useCallback(
    (nodeId: string) => {
      const byId = indexNodes(ir);
      const current = useWorkspaceStore.getState().expandedModules;
      const next = getExpansionToReveal(nodeId, byId, current);
      setExpandedModules(next);
      selectNode(nodeId);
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
    }, 90);
    return () => window.clearTimeout(timer);
  }, [focusRequest, fitView]);

  return (
    <div className="workspace-page">
      <div className="workspace-topbar">
        <div className="workspace-identity">
          <Link to="/library" className="back-link" aria-label="返回模型库">
            <ArrowLeft size={15} />
          </Link>
          <span className="topbar-sep" />
          <div className="workspace-title">
            <div className="workspace-title__line">
              <h1 title={record.name}>{record.name}</h1>
              <span className="version-chip">{record.version}</span>
              <span className="status-pill status-pill--parsed">
                <span className="status-pill__dot" />
                PARSED
              </span>
            </div>
            <div className="workspace-subline">
              MODEL IR / {formatCompactNumber(ir.summary.total_parameters)} PARAMS /{' '}
              {ir.summary.node_count} NODES / {ir.summary.module_count} MODULES
            </div>
          </div>
        </div>

        <div className="mode-tabs" role="tablist" aria-label="可视化模式">
          <button type="button" role="tab" aria-selected="true" className="mode-tab is-active">
            2D 结构
          </button>
          <button
            type="button"
            role="tab"
            aria-selected="false"
            className="mode-tab"
            disabled
            title="3D 空间将在 V0.3 提供"
          >
            3D 空间 <span>V0.3</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected="false"
            className="mode-tab"
            disabled
            title="真实前向回放将在 V0.5 提供"
          >
            计算回放 <span>V0.5</span>
          </button>
        </div>
      </div>

      <div className="workspace-grid">
        <ModelOutline
          ir={ir}
          selectedNodeId={selectedNodeId}
          expanded={expandedModules}
          onFocusNode={focusNode}
          onToggleModule={toggleModule}
        />
        <GraphCanvas ir={ir} />
        <NodeInspector
          ir={ir}
          node={selectedNode}
          expanded={expandedModules}
          onSelect={focusNode}
          onClose={() => selectNode(null)}
        />
      </div>
    </div>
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
      <main className="workspace-loading">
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
              className="button button--primary"
              onClick={() => void load(true)}
            >
              <RefreshCw size={15} /> 重试
            </button>
            <Link to="/library" className="button button--ghost">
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
        <Link to="/library" className="button button--primary">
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
              className="button button--primary"
              onClick={() => void load(true)}
            >
              <RefreshCw size={15} /> 重试
            </button>
            <Link to="/library" className="button button--ghost">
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
      <main className="workspace-loading">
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
          <div className="workspace-error-strip" role="alert">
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
        <Link to="/library" className="button button--primary">
          返回模型库
        </Link>
      </WorkspaceMessage>
    );
  }
  return <WorkspaceLoader key={modelId} modelId={modelId} />;
}
