/* eslint-disable react-hooks/set-state-in-effect -- URL selection and async model-pair synchronisation */
import { ReactFlowProvider } from '@xyflow/react';
import {
  ArrowLeftRight,
  Box,
  GitCompareArrows,
  LoaderCircle,
  TriangleAlert,
  Workflow,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { GraphCanvas } from '../components/GraphCanvas';
import { ThreeStructureScene } from '../components/ThreeStructureScene';
import { getModelIR, getModelTrace, listModelTraces, listModels, toErrorMessage } from '../lib/api';
import {
  DIFF_STATUS_COLOR,
  buildDiffOverlay,
  edgeStatusLabel,
  nodeStatusLabel,
  type DiffStatus,
  type EdgeDiff,
  type ModelDiff,
  type NodeDiff,
} from '../lib/modelDiff';
import { buildModelDiffAsync } from '../lib/modelDiffAsync';
import { formatCompactNumber, formatInteger, formatTensor } from '../lib/format';
import { useFlowPlayback } from '../lib/useFlowPlayback';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelRecord } from '../types/model';

type CompareView = '2d' | '3d';
type DiffTab = 'nodes' | 'edges';

interface FlopPair {
  left: number | null;
  right: number | null;
  loading: boolean;
}

function countLayers(ir: ModelIR): number {
  const blocks = ir.nodes.filter(
    (node) => node.kind === 'module' && node.category === 'block',
  ).length;
  if (blocks > 0) return blocks;
  return ir.nodes.filter((node) => node.kind === 'module' && node.parent_id === null).length;
}

function tensorLine(tensors: ModelIR['inputs']): string {
  if (tensors.length === 0) return '—';
  return tensors.map((tensor) => `${tensor.name} · ${formatTensor(tensor)}`).join(' + ');
}

function deltaClass(delta: number): string {
  if (delta > 0) return 'is-positive';
  if (delta < 0) return 'is-negative';
  return 'is-zero';
}

async function latestFlops(modelId: string): Promise<number | null> {
  const listing = await listModelTraces(modelId);
  const summary = listing.items.find((item) => item.status === 'completed');
  if (!summary) return null;
  const trace = await getModelTrace(modelId, summary.id);
  return trace.flops_estimate?.estimated_flops ?? null;
}

function statusPill(status: DiffStatus, label: string) {
  return (
    <span
      className={`compare-status-pill compare-status-pill--${status}`}
      style={{ borderColor: DIFF_STATUS_COLOR[status] }}
    >
      {label}
    </span>
  );
}

function nodeDisplayName(node: NodeDiff): string {
  return node.right?.name ?? node.left?.name ?? '—';
}

function ChangeDetails({ changes }: { changes: NodeDiff['changes'] }) {
  if (changes.length === 0) return null;
  return (
    <div className="compare-change-details">
      {changes.slice(0, 8).map((change) => (
        <div key={change.field}>
          <code>{change.field}</code>
          <span>{change.left}</span>
          <i>→</i>
          <span>{change.right}</span>
        </div>
      ))}
      {changes.length > 8 && <small>还有 {changes.length - 8} 个字段变化</small>}
    </div>
  );
}

function NodeDiffList({ diff }: { diff: ModelDiff }) {
  const changed = diff.nodes.filter((node) => node.status !== 'unchanged');
  return (
    <div className="compare-node-list" data-node-diff-count={changed.length}>
      {changed.map((node) => (
        <details
          key={node.key}
          className={`compare-node-item is-${node.status}`}
          data-diff-status={node.status}
        >
          <summary>
            <span
              className="compare-node-item__dot"
              style={{ background: DIFF_STATUS_COLOR[node.status] }}
            />
            <strong>{nodeDisplayName(node)}</strong>
            {statusPill(node.status, nodeStatusLabel(node.status))}
            {node.right?.op_type && <small>{node.right.op_type}</small>}
          </summary>
          <div className="compare-node-item__body">
            {node.status === 'uncertain' && (
              <p className="compare-uncertain-line">
                左 {node.left?.name} ↔ 右 {node.right?.name} · 相似度{' '}
                {node.similarity === null ? '—' : node.similarity.toFixed(2)}（无法确定）
              </p>
            )}
            {node.status === 'modified' && <ChangeDetails changes={node.changes} />}
            {node.status === 'added' && (
              <p>
                新增于右模型 · {node.right?.op_type} · {node.right?.name}
              </p>
            )}
            {node.status === 'removed' && (
              <p>
                仅存在于左模型 · {node.left?.op_type} · {node.left?.name}
              </p>
            )}
          </div>
        </details>
      ))}
    </div>
  );
}

function EdgeDiffList({ diff }: { diff: ModelDiff }) {
  const changed = diff.edges.filter((edge) => edge.status !== 'unchanged');
  return (
    <div className="compare-edge-list" data-edge-diff-count={changed.length}>
      {changed.length === 0 && <p className="compare-empty-list">两个模型的连接完全相同。</p>}
      {changed.map((edge: EdgeDiff) => (
        <details
          key={edge.key}
          className={`compare-edge-item is-${edge.status}`}
          data-diff-status={edge.status}
        >
          <summary>
            <span>{statusPill(edge.status, edgeStatusLabel(edge.status))}</span>
            <code>
              {edge.right?.source ?? edge.left?.source} → {edge.right?.target ?? edge.left?.target}
            </code>
          </summary>
          <p>
            {edge.reason && `${edge.reason} · `}
            {edge.right &&
              `右 tensor: ${edge.right.tensor} · ports ${edge.right.source_port} → ${edge.right.target_port}`}
            {!edge.right &&
              `左 tensor: ${edge.left?.tensor} · ports ${edge.left?.source_port} → ${edge.left?.target_port}`}
          </p>
        </details>
      ))}
    </div>
  );
}

function CompareStage({
  ir,
  diff,
  overlay,
  view,
  onViewChange,
}: {
  ir: ModelIR;
  diff: ModelDiff;
  overlay: ReturnType<typeof buildDiffOverlay>['overlay'];
  view: CompareView;
  onViewChange: (view: CompareView) => void;
}) {
  const playback = useFlowPlayback(ir);
  const [tab, setTab] = useState<DiffTab>('nodes');

  return (
    <div className="compare-main">
      <section className="nv-panel compare-stage" aria-label="差异高亮结构图">
        <div className="compare-stage__bar">
          <div className="compare-view-switch" role="tablist" aria-label="对比结构视图">
            <button
              type="button"
              role="tab"
              aria-selected={view === '2d'}
              className={view === '2d' ? 'is-active' : ''}
              onClick={() => onViewChange('2d')}
            >
              <Workflow size={14} /> 2D 差异图
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === '3d'}
              className={view === '3d' ? 'is-active' : ''}
              onClick={() => onViewChange('3d')}
            >
              <Box size={14} /> 3D 差异
            </button>
          </div>
          <div className="compare-diff-legend" aria-label="差异图例">
            {(['added', 'removed', 'modified', 'uncertain'] as DiffStatus[]).map((status) => (
              <span key={status}>
                <i style={{ background: DIFF_STATUS_COLOR[status] }} />
                {nodeStatusLabel(status)}
              </span>
            ))}
          </div>
        </div>
        <div className="compare-stage__body" data-compare-view={view}>
          {view === '2d' ? (
            <GraphCanvas ir={ir} diff={overlay} />
          ) : (
            <ThreeStructureScene ir={ir} playback={playback} diff={overlay} showPlayback={false} />
          )}
        </div>
        <p className="compare-stage__hint">
          应用右模型基准 + 左侧删除 ghosts · 节点/边颜色对应上方图例 · 选中节点与展开状态在 2D / 3D
          间共享
        </p>
      </section>

      <aside className="nv-panel compare-diff-panel" aria-label="差异清单">
        <div className="compare-diff-panel__tabs" role="tablist" aria-label="差异类型">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'nodes'}
            className={tab === 'nodes' ? 'is-active' : ''}
            onClick={() => setTab('nodes')}
          >
            节点差异
            <b>{diff.nodes.filter((node) => node.status !== 'unchanged').length}</b>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'edges'}
            className={tab === 'edges' ? 'is-active' : ''}
            onClick={() => setTab('edges')}
          >
            连接差异
            <b>{diff.edges.filter((edge) => edge.status !== 'unchanged').length}</b>
          </button>
        </div>
        {diff.uncertainPairs.length > 0 && (
          <div className="compare-uncertain-box" role="status">
            <strong>未确定匹配关系 · {diff.uncertainPairs.length} 对</strong>
            {diff.uncertainPairs.map((pair) => (
              <span key={`${pair.leftId}->${pair.rightId}`}>
                <code>{pair.leftName}</code> ↔ <code>{pair.rightName}</code>
                <small>相似度 {pair.similarity.toFixed(2)}</small>
              </span>
            ))}
          </div>
        )}
        <div className="compare-diff-list">
          {tab === 'nodes' ? <NodeDiffList diff={diff} /> : <EdgeDiffList diff={diff} />}
        </div>
      </aside>
    </div>
  );
}

export function ModelComparePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [leftId, setLeftId] = useState(() => searchParams.get('left') ?? '');
  const [rightId, setRightId] = useState(() => searchParams.get('right') ?? '');
  const [pair, setPair] = useState<{ left: ModelIR; right: ModelIR } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [flops, setFlops] = useState<FlopPair>({ left: null, right: null, loading: false });
  const [view, setView] = useState<CompareView>('2d');
  const [diffResult, setDiffResult] = useState<{
    forPair: { left: ModelIR; right: ModelIR };
    value: ModelDiff;
  } | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffError, setDiffError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setModelsLoading(true);
    void listModels()
      .then((response) => {
        if (!cancelled) setModels(response.items.filter((item) => item.parse_status === 'parsed'));
      })
      .catch((caught) => {
        if (!cancelled) setError(toErrorMessage(caught));
      })
      .finally(() => {
        if (!cancelled) setModelsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function updatePair(nextLeft: string, nextRight: string) {
    setLeftId(nextLeft);
    setRightId(nextRight);
    const nextParams = new URLSearchParams(searchParams);
    if (nextLeft) nextParams.set('left', nextLeft);
    else nextParams.delete('left');
    if (nextRight) nextParams.set('right', nextRight);
    else nextParams.delete('right');
    setSearchParams(nextParams, { replace: true });
  }

  useEffect(() => {
    if (models.length === 0) return;
    const hasLeft = Boolean(leftId && models.some((model) => model.id === leftId));
    const hasRight = Boolean(rightId && models.some((model) => model.id === rightId));
    if (!hasLeft || !hasRight) {
      if (!hasLeft && !hasRight && models.length >= 2) {
        // Prefer a same-name/version pair when one exists, otherwise the two
        // most recently updated models.
        const grouped = new Map<string, ModelRecord[]>();
        for (const model of models) {
          grouped.set(model.name, [...(grouped.get(model.name) ?? []), model]);
        }
        const versionPair = [...grouped.values()].find((items) => items.length >= 2);
        if (versionPair) updatePair(versionPair[0].id, versionPair[1].id);
        else updatePair(models[0].id, models[1].id);
      } else if (!hasLeft && hasRight) {
        const candidate =
          models.find(
            (model) =>
              model.id !== rightId &&
              model.name === models.find((item) => item.id === rightId)?.name,
          ) ?? models.find((model) => model.id !== rightId);
        if (candidate) updatePair(candidate.id, rightId);
      } else if (hasLeft && !hasRight) {
        const leftName = models.find((item) => item.id === leftId)?.name;
        const candidate =
          models.find((model) => model.id !== leftId && model.name === leftName) ??
          models.find((model) => model.id !== leftId);
        if (candidate) updatePair(leftId, candidate.id);
      }
    }
    // updatePair is intentionally recreated from the current URL state.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [models, leftId, rightId]);

  useEffect(() => {
    if (!leftId || !rightId) {
      setPair(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    void Promise.all([getModelIR(leftId), getModelIR(rightId)])
      .then(([left, right]) => {
        if (cancelled) return;
        setPair({ left, right });
      })
      .catch((caught) => {
        if (!cancelled) {
          setPair(null);
          setError(toErrorMessage(caught));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [leftId, rightId]);

  useEffect(() => {
    if (!leftId || !rightId) return;
    let cancelled = false;
    setFlops({ left: null, right: null, loading: true });
    void Promise.all([latestFlops(leftId), latestFlops(rightId)])
      .then(([left, right]) => {
        if (!cancelled) setFlops({ left, right, loading: false });
      })
      .catch(() => {
        if (!cancelled) setFlops({ left: null, right: null, loading: false });
      });
    return () => {
      cancelled = true;
    };
  }, [leftId, rightId]);

  useEffect(() => {
    if (!pair) {
      setDiffResult(null);
      setDiffLoading(false);
      setDiffError(null);
      return;
    }
    const forPair = pair;
    const controller = new AbortController();
    let active = true;
    setDiffResult(null);
    setDiffLoading(true);
    setDiffError(null);
    void buildModelDiffAsync(forPair.left, forPair.right, controller.signal)
      .then((nextDiff) => {
        if (active) setDiffResult({ forPair, value: nextDiff });
      })
      .catch((caught: unknown) => {
        if (active && (caught as Error).name !== 'AbortError') {
          setDiffError(toErrorMessage(caught));
        }
      })
      .finally(() => {
        if (active) setDiffLoading(false);
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [pair]);

  const diff = diffResult?.forPair === pair ? diffResult.value : null;
  const overlay = useMemo(
    () => (pair && diff ? buildDiffOverlay(pair.left, pair.right, diff) : null),
    [pair, diff],
  );

  useEffect(() => {
    if (!overlay) return;
    const store = useWorkspaceStore.getState();
    store.reset();
    store.setExpandedModules(
      Object.fromEntries(
        overlay.ir.nodes
          .filter((node) => node.kind === 'module' && node.parent_id === null)
          .map((node) => [node.id, true]),
      ),
    );
    const firstChanged = diff?.nodes.find(
      (node) => node.status !== 'unchanged' && node.right && node.right.kind !== 'module',
    );
    if (firstChanged?.rightId) store.selectNode(firstChanged.rightId);
  }, [diff, overlay]);

  const leftRecord = models.find((model) => model.id === leftId) ?? null;
  const rightRecord = models.find((model) => model.id === rightId) ?? null;
  const leftLabel = pair?.left.name ?? leftRecord?.name ?? '左模型';
  const rightLabel = pair?.right.name ?? rightRecord?.name ?? '右模型';

  const parameterDelta =
    (pair?.right.summary.total_parameters ?? 0) - (pair?.left.summary.total_parameters ?? 0);
  const layerDelta = (pair ? countLayers(pair.right) : 0) - (pair ? countLayers(pair.left) : 0);
  const flopsDelta = flops.left !== null && flops.right !== null ? flops.right - flops.left : null;

  function swapPair() {
    updatePair(rightId, leftId);
    setView('2d');
  }

  return (
    <ReactFlowProvider>
      <main className="nv-compare-page">
        <header className="nv-compare-head">
          <div>
            <span className="nv-kicker">
              <i />
              MODEL COMPARE · V0.7
            </span>
            <h1>
              <GitCompareArrows size={29} /> 模型对比
            </h1>
            <p>同时加载两个模型或同一模型的两个版本：节点匹配、连接差异与指标并排核对。</p>
          </div>
          <div className="nv-compare-selectors">
            <label>
              <span>LEFT</span>
              <select
                aria-label="左侧模型"
                value={leftId}
                onChange={(event) => updatePair(event.target.value, rightId)}
              >
                <option value="">选择左模型…</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name} · {model.version} · {model.format}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              className="compare-swap"
              aria-label="交换左右模型"
              title="交换左右模型"
              onClick={swapPair}
              disabled={!leftId || !rightId}
            >
              <ArrowLeftRight size={16} />
            </button>
            <label>
              <span>RIGHT</span>
              <select
                aria-label="右侧模型"
                value={rightId}
                onChange={(event) => updatePair(leftId, event.target.value)}
              >
                <option value="">选择右模型…</option>
                {models.map((model) => (
                  <option key={model.id} value={model.id}>
                    {model.name} · {model.version} · {model.format}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </header>

        {modelsLoading && (
          <div className="compare-loading">
            <LoaderCircle size={18} className="spin" /> 正在读取模型库…
          </div>
        )}
        {!modelsLoading && models.length === 0 && (
          <div className="compare-empty">
            <strong>模型库里还没有已解析模型。</strong>
            <Link to="/library" className="nv-button nv-button--primary">
              去模型库导入
            </Link>
          </div>
        )}
        {(error || diffError) && (
          <div className="trace-error" role="alert">
            <TriangleAlert size={14} /> {error ?? diffError}
          </div>
        )}
        {loading && (
          <div className="compare-loading">
            <LoaderCircle size={18} className="spin" /> 正在同时加载两个 Model IR…
          </div>
        )}
        {!loading && models.length > 0 && (!leftId || !rightId) && (
          <div className="compare-empty">
            <strong>请选择左右两个已解析模型。</strong>
            <span>也可以选择同一名称的 v1 / v2 两个版本。</span>
          </div>
        )}
        {pair && diff && overlay && (
          <>
            <section className="nv-panel compare-metrics" aria-label="对比指标">
              <div className="compare-identity compare-identity--left">
                <span>LEFT · 基准</span>
                <strong>{leftLabel}</strong>
                <small>
                  {pair.left.version} · {pair.left.framework.toUpperCase()} · {leftId}
                </small>
              </div>
              <div className="compare-identity compare-identity--right">
                <span>RIGHT · 对比</span>
                <strong>{rightLabel}</strong>
                <small>
                  {pair.right.version} · {pair.right.framework.toUpperCase()} · {rightId}
                </small>
              </div>
              <div className="compare-metric-table">
                <div className="compare-metric-row compare-metric-row--head">
                  <span>指标</span>
                  <span>左模型</span>
                  <span>右模型</span>
                  <span>Δ (右 − 左)</span>
                </div>
                <div className="compare-metric-row">
                  <span title="顶层 category=block 的模块数；无 Block 时取顶层模块数">
                    Block 层数
                  </span>
                  <b>{countLayers(pair.left)}</b>
                  <b>{countLayers(pair.right)}</b>
                  <em className={deltaClass(layerDelta)}>
                    {layerDelta > 0 ? '+' : ''}
                    {layerDelta}
                  </em>
                </div>
                <div className="compare-metric-row">
                  <span>参数量</span>
                  <b title={formatInteger(pair.left.summary.total_parameters)}>
                    {formatCompactNumber(pair.left.summary.total_parameters)}
                  </b>
                  <b title={formatInteger(pair.right.summary.total_parameters)}>
                    {formatCompactNumber(pair.right.summary.total_parameters)}
                  </b>
                  <em className={deltaClass(parameterDelta)}>
                    {parameterDelta > 0 ? '+' : ''}
                    {formatInteger(parameterDelta)}
                  </em>
                </div>
                <div
                  className={`compare-metric-row compare-metric-row--text ${tensorLine(pair.left.inputs) === tensorLine(pair.right.inputs) ? '' : 'is-changed'}`}
                >
                  <span>输入维度</span>
                  <b>{tensorLine(pair.left.inputs)}</b>
                  <b>{tensorLine(pair.right.inputs)}</b>
                  <em>
                    {tensorLine(pair.left.inputs) === tensorLine(pair.right.inputs)
                      ? '相同'
                      : '变化'}
                  </em>
                </div>
                <div
                  className={`compare-metric-row compare-metric-row--text ${tensorLine(pair.left.outputs) === tensorLine(pair.right.outputs) ? '' : 'is-changed'}`}
                >
                  <span>输出维度</span>
                  <b>{tensorLine(pair.left.outputs)}</b>
                  <b>{tensorLine(pair.right.outputs)}</b>
                  <em>
                    {tensorLine(pair.left.outputs) === tensorLine(pair.right.outputs)
                      ? '相同'
                      : '变化'}
                  </em>
                </div>
                <div className={`compare-metric-row ${flopsDelta === 0 ? '' : 'is-changed'}`}>
                  <span title="最新 completed Trace 的模块级 FLOPs 估算">
                    计算量 <small>估算</small>
                  </span>
                  <b>
                    {flops.loading
                      ? '…'
                      : flops.left === null
                        ? '—'
                        : formatCompactNumber(flops.left)}
                  </b>
                  <b>
                    {flops.loading
                      ? '…'
                      : flops.right === null
                        ? '—'
                        : formatCompactNumber(flops.right)}
                  </b>
                  <em className={flopsDelta === null ? '' : deltaClass(flopsDelta)}>
                    {flops.loading
                      ? '…'
                      : flopsDelta === null
                        ? '需运行 Trace'
                        : `${flopsDelta > 0 ? '+' : flopsDelta < 0 ? '−' : ''}${formatCompactNumber(
                            Math.abs(flopsDelta),
                          )}`}
                  </em>
                </div>
              </div>
              <div className="compare-counts" aria-label="差异计数">
                <span>
                  <i style={{ background: DIFF_STATUS_COLOR.added }} />
                  新增 <b>{diff.summary.nodes.added}</b>
                </span>
                <span>
                  <i style={{ background: DIFF_STATUS_COLOR.removed }} />
                  删除 <b>{diff.summary.nodes.removed}</b>
                </span>
                <span>
                  <i style={{ background: DIFF_STATUS_COLOR.modified }} />
                  修改 <b>{diff.summary.nodes.modified}</b>
                </span>
                <span>
                  <i style={{ background: DIFF_STATUS_COLOR.uncertain }} />
                  未确定 <b>{diff.summary.uncertainPairs} 对</b>
                </span>
                <span>
                  连接{' '}
                  <b>
                    {diff.summary.edges.added} / {diff.summary.edges.removed} /{' '}
                    {diff.summary.edges.modified}
                  </b>{' '}
                  新增 / 删除 / 修改
                </span>
                {diff.summary.edges.uncertain > 0 && (
                  <span>
                    未确定连接 <b>{diff.summary.edges.uncertain}</b>
                  </span>
                )}
                <span title="分组后实际计算的候选相似度次数（带缓存上限）">
                  候选比较 <b>{diff.stats.candidateComparisons}</b>
                </span>
              </div>
            </section>

            <CompareStage
              ir={overlay.ir}
              diff={diff}
              overlay={overlay.overlay}
              view={view}
              onViewChange={setView}
            />
          </>
        )}
        {!loading && pair && !diff && !diffError && (
          <div className="compare-loading">
            {diffLoading ? (
              <>
                <LoaderCircle size={18} className="spin" /> 正在后台计算差异…
              </>
            ) : (
              '等待差异计算…'
            )}
          </div>
        )}
      </main>
    </ReactFlowProvider>
  );
}
