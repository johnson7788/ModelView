import {
  Activity,
  Box,
  ChartNoAxesColumnIncreasing,
  Check,
  Download,
  Layers,
  LoaderCircle,
  TriangleAlert,
} from 'lucide-react';
import { useEffect, useMemo, useState, type CSSProperties } from 'react';

import { getModelTrace, listModelTraces, toErrorMessage } from '../lib/api';
import { formatCompactNumber, formatInteger, formatShape } from '../lib/format';
import { orderedTopLevelNodes } from '../lib/modelInsight';
import type { ModelIR } from '../types/model';
import type { TraceTensor, TraceTensorStats, TraceRun } from '../types/trace';

interface AnalysisPanelProps {
  ir: ModelIR;
  onOpenTrace: () => void;
}

function tensorSummary(tensors: TraceTensor[]): string {
  if (tensors.length === 0) return '—';
  return tensors
    .map((tensor) => `${tensor.dtype} ${tensor.shape ? `[${tensor.shape.join(', ')}]` : '未知'}`)
    .join(' · ');
}

function formatFlops(value: number): string {
  if (value >= 1_000_000_000) return `${(value / 1_000_000_000).toFixed(2)} GFLOPs`;
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)} MFLOPs`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)} KFLOPs`;
  return `${value} FLOPs`;
}

function ActivationBars({ stats }: { stats: TraceTensorStats }) {
  const peak = Math.max(...stats.sample.map((value) => Math.abs(value)), 0.00001);
  return (
    <span className="analysis-vector-strip" aria-hidden="true">
      {stats.sample.map((value, index) => (
        <i
          key={index}
          title={value.toFixed(4)}
          style={{ height: `${Math.max(8, (Math.abs(value) / peak) * 100)}%` }}
        />
      ))}
    </span>
  );
}

function ActivationSummary({ stats }: { stats: TraceTensorStats }) {
  return (
    <div className="analysis-activation-row">
      <div className="analysis-activation-row__head">
        <code>{stats.mean === null ? '—' : `mean ${stats.mean.toFixed(4)}`}</code>
        <code>{stats.std === null ? '—' : `std ${stats.std.toFixed(4)}`}</code>
        <code>{stats.min === null ? '—' : `min ${stats.min.toFixed(3)}`}</code>
        <code>{stats.max === null ? '—' : `max ${stats.max.toFixed(3)}`}</code>
      </div>
      <ActivationBars stats={stats} />
      <small>真实输出样本前 {stats.sample.length} 个元素</small>
    </div>
  );
}

export function AnalysisPanel({ ir, onOpenTrace }: AnalysisPanelProps) {
  const [trace, setTrace] = useState<TraceRun | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attentionNodeId, setAttentionNodeId] = useState<string | null>(null);
  const [attentionHead, setAttentionHead] = useState(0);

  useEffect(() => {
    let cancelled = false;
    async function loadLatestTrace() {
      try {
        const listing = await listModelTraces(ir.model_id);
        const latest =
          listing.items.find((item) => item.status === 'completed') ?? listing.items[0];
        if (!latest) return;
        const loaded = await getModelTrace(ir.model_id, latest.id);
        if (!cancelled) setTrace(loaded);
      } catch (caught) {
        if (!cancelled) setError(toErrorMessage(caught));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    void loadLatestTrace();
    return () => {
      cancelled = true;
    };
  }, [ir.model_id]);

  const topParamLayers = useMemo(
    () =>
      orderedTopLevelNodes(ir).filter(
        (node) => node.parameters !== null && node.parameters.total > 0,
      ),
    [ir],
  );
  const topParamSum = topParamLayers.reduce(
    (total, node) => total + (node.parameters?.total ?? 0),
    0,
  );
  const parameterTotal = trace?.parameter_summary?.total ?? ir.summary.total_parameters;
  const parameterMatches = trace?.parameter_summary
    ? trace.parameter_summary.total === ir.summary.total_parameters
    : null;
  const layerTotalMatches = topParamSum === parameterTotal;
  const activationRows = trace
    ? trace.events.filter(
        (event) => event.is_leaf && event.outputs.some((tensor) => tensor.stats !== null),
      )
    : [];
  const shapeSteps = trace ? trace.events.filter((event) => event.is_leaf) : [];
  const attentionCandidates = useMemo(
    () => ir.nodes.filter((node) => node.category === 'attention'),
    [ir],
  );
  const capturedAttention = trace?.attention ?? [];
  const selectedAttention =
    capturedAttention.find((capture) => capture.node_id === attentionNodeId) ??
    capturedAttention[0] ??
    null;
  const safeHead = Math.min(attentionHead, Math.max(0, (selectedAttention?.num_heads ?? 1) - 1));
  const attentionMatrix = selectedAttention?.heads[safeHead]?.values ?? [];
  const unavailableAttention = attentionCandidates.filter(
    (node) =>
      !capturedAttention.some(
        (capture) => capture.node_id === node.id || capture.module_path === node.name,
      ),
  );
  const embeddingEvent =
    trace?.events.find(
      (event) =>
        event.module_class.toLowerCase() === 'embedding' &&
        event.outputs.some((tensor) => (tensor.stats?.sample.length ?? 0) > 0),
    ) ?? null;
  const embeddingOutput = embeddingEvent?.outputs[0] ?? null;
  const embeddingLength =
    embeddingOutput?.shape && embeddingOutput.shape.length > 0
      ? embeddingOutput.shape[embeddingOutput.shape.length - 1]
      : null;
  const embeddingVector = embeddingOutput?.stats?.sample.slice(0, embeddingLength ?? 16) ?? [];
  const flops = trace?.flops_estimate ?? null;
  const attentionCandidatesById = new Map(attentionCandidates.map((node) => [node.id, node]));

  function downloadReport() {
    if (!trace) return;
    const report = {
      schema_version: 1,
      generated_at: new Date().toISOString(),
      model: {
        id: ir.model_id,
        name: ir.name,
        version: ir.version,
        framework: ir.framework,
      },
      structure: {
        nodes: ir.summary.node_count,
        modules: ir.summary.module_count,
        edges: ir.summary.edge_count,
        inputs: ir.inputs.map((tensor) => ({
          name: tensor.name,
          dtype: tensor.dtype,
          shape: tensor.shape,
        })),
        outputs: ir.outputs.map((tensor) => ({
          name: tensor.name,
          dtype: tensor.dtype,
          shape: tensor.shape,
        })),
      },
      measured: {
        label: 'measured',
        trace_id: trace.id,
        mode: trace.mode,
        input_source: trace.input_source,
        duration_ms: trace.duration_ms,
        event_count: trace.event_count,
        created_at: trace.created_at,
        parameter_summary: trace.parameter_summary,
        parameter_check: {
          ir_total: ir.summary.total_parameters,
          matches: parameterMatches,
        },
      },
      estimated: {
        label: 'estimated',
        flops: trace.flops_estimate,
      },
      attention: {
        captured: trace.attention.map(({ heads, ...capture }) => ({
          ...capture,
          head_count: heads.length,
        })),
        unavailable: unavailableAttention.map((node) => node.name),
      },
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `ModelView-analysis-${ir.model_id}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  return (
    <section
      className="analysis-panel"
      aria-labelledby="analysis-title"
      data-analysis-ready={trace ? 'true' : 'false'}
      data-analysis-node-count={String(ir.summary.node_count)}
    >
      <header className="analysis-head">
        <div>
          <span className="nv-kicker">
            <i />
            MODEL ANALYSIS · ESTIMATE / MEASURED
          </span>
          <h2 id="analysis-title">计算分析</h2>
          <p>参数、形状变化、Attention、激活值与 FLOPs：估算与实测分栏呈现。</p>
        </div>
        <div className="analysis-head__actions">
          <span className={`analysis-source${trace ? ' is-ready' : ''}`}>
            {trace ? `MEASURED TRACE ${trace.id}` : 'TRACE REQUIRED'}
          </span>
          <button
            type="button"
            className="nv-button nv-button--ghost"
            onClick={downloadReport}
            disabled={!trace}
          >
            <Download size={14} /> 下载分析报告
          </button>
        </div>
      </header>

      {error && (
        <div className="trace-error" role="alert">
          <TriangleAlert size={14} /> {error}
        </div>
      )}

      {loading && (
        <div className="trace-loading">
          <LoaderCircle size={14} className="spin" /> 正在读取最新 Trace…
        </div>
      )}

      {!loading && !trace && (
        <div className="analysis-empty">
          {ir.framework === 'pytorch' ? (
            <>
              <strong>还没有可用于内部状态分析的 Trace。</strong>
              <p>
                FLOPs、激活统计、Attention 权重与 Shape 变化需要一次真实的前向执行。
                请到动态演示页运行「前向 Trace」。
              </p>
              <button type="button" className="nv-button nv-button--primary" onClick={onOpenTrace}>
                <Activity size={15} /> 去动态演示运行 Trace
              </button>
            </>
          ) : (
            <>
              <strong>
                {ir.format === 'architecture'
                  ? '配置推导图暂无真实前向 Trace。'
                  : 'ONNX 模型暂无真实前向 Trace。'}
              </strong>
              <p>
                {ir.format === 'architecture'
                  ? '当前图来自 config.json 与可选索引，参数为估算值。没有下载权重，不能采集 FLOPs、激活值、Embedding 或 Attention 热力图；请导入可执行的 PyTorch 模型运行 Trace。'
                  : '参数统计仍来自 Model IR；FLOPs、激活值、Embedding 与 Attention 热力图当前 仅支持 PyTorch Forward Hooks。请在模型库导入 PyTorch 模型后运行 Trace。'}
              </p>
            </>
          )}
        </div>
      )}

      <div className="analysis-scroll">
        <section className="analysis-block" aria-labelledby="analysis-parameters-title">
          <div className="analysis-block__title">
            <span>
              <ChartNoAxesColumnIncreasing size={15} />
              <h3 id="analysis-parameters-title">参数统计</h3>
            </span>
            <em>MEASURED · parameter snapshot</em>
          </div>
          <div className="analysis-stat-grid">
            <div>
              <span>总参数量</span>
              <strong>{formatCompactNumber(parameterTotal)}</strong>
              <small>{formatInteger(parameterTotal)} params</small>
            </div>
            <div>
              <span>可训练参数</span>
              <strong>
                {trace?.parameter_summary
                  ? formatCompactNumber(trace.parameter_summary.trainable)
                  : '—'}
              </strong>
              <small>
                {trace?.parameter_summary
                  ? `${Math.round((trace.parameter_summary.trainable / Math.max(1, parameterTotal)) * 100)}% of total`
                  : '需要真实 Trace'}
              </small>
            </div>
            <div>
              <span>冻结参数</span>
              <strong>
                {trace?.parameter_summary
                  ? formatCompactNumber(trace.parameter_summary.frozen)
                  : '—'}
              </strong>
              <small>
                {trace?.parameter_summary
                  ? `${trace.parameter_summary.unique_tensors} 个张量`
                  : '按 requires_grad'}
              </small>
            </div>
            <div className="is-check">
              <span>框架核对</span>
              <strong>
                {parameterMatches === null ? '待 Trace' : parameterMatches ? '一致' : '不一致'}
              </strong>
              <small>
                {trace?.parameter_summary
                  ? `IR ${formatInteger(ir.summary.total_parameters)} / framework ${formatInteger(trace.parameter_summary.total)}`
                  : `IR 汇总 ${formatInteger(ir.summary.total_parameters)}`}
              </small>
            </div>
          </div>
          <div className="analysis-parameter-facts">
            <span>
              共享权重已按 tensor id 去重 · 别名 {trace?.parameter_summary?.shared_aliases ?? '—'}
            </span>
            <span className={layerTotalMatches ? 'is-ok' : 'is-bad'}>
              {layerTotalMatches ? '顶层各层合计与总参数一致' : '顶层各层合计与总参数不一致'}
            </span>
          </div>
          <div className="analysis-layer-list" aria-label="各层参数量">
            {topParamLayers.map((node) => {
              const total = node.parameters?.total ?? 0;
              const ratio = Math.max(2, (total / Math.max(1, parameterTotal)) * 100);
              return (
                <div className="analysis-layer-row" key={node.id}>
                  <div>
                    <strong title={node.name}>{node.name}</strong>
                    <small>
                      {node.op_type} · {node.category}
                    </small>
                  </div>
                  <span className="analysis-layer-row__bar">
                    <i style={{ width: `${ratio}%` }} />
                  </span>
                  <code>{formatCompactNumber(total)}</code>
                </div>
              );
            })}
          </div>
        </section>

        <section className="analysis-block" aria-labelledby="analysis-flops-title">
          <div className="analysis-block__title">
            <span>
              <Layers size={15} />
              <h3 id="analysis-flops-title">计算量估算</h3>
            </span>
            <em>ESTIMATED · 非性能基准</em>
          </div>
          {flops ? (
            <>
              <div className="analysis-stat-grid analysis-stat-grid--three">
                <div>
                  <span>估算 FLOPs</span>
                  <strong>{formatFlops(flops.estimated_flops)}</strong>
                  <small>{formatInteger(flops.estimated_flops)} FLOPs</small>
                </div>
                <div>
                  <span>估算 MACs</span>
                  <strong>{formatFlops(flops.estimated_macs)}</strong>
                  <small>{formatInteger(flops.estimated_macs)} MACs</small>
                </div>
                <div>
                  <span>口径 / 覆盖</span>
                  <strong>{flops.method}</strong>
                  <small>
                    {flops.covered_events} 个 leaf 模块调用 · {flops.input_source}
                  </small>
                </div>
              </div>
              <p className="analysis-formula">
                输入尺寸：
                {flops.input_shapes
                  .map((shape) => (shape ? `[${shape.join(', ')}]` : '未知'))
                  .join(' · ')}{' '}
                · {flops.notes}
              </p>
              <div className="analysis-uncovered">
                <span>未覆盖 FX 算子</span>
                {flops.uncovered_fx_ops.length === 0 ? (
                  <code>无</code>
                ) : (
                  flops.uncovered_fx_ops.map((item) => <code key={item}>{item}</code>)
                )}
                {flops.uncovered_containers.map((item) => (
                  <code key={item} className="is-warn">
                    {item}
                  </code>
                ))}
                {flops.unsupported_leaves.map((item) => (
                  <code key={item} className="is-warn">
                    {item}
                  </code>
                ))}
              </div>
              <div className="analysis-flop-layers">
                {flops.layers
                  .slice()
                  .sort((a, b) => b.flops - a.flops)
                  .slice(0, 8)
                  .map((layer) => (
                    <div key={layer.event_id}>
                      <code>{layer.module_path}</code>
                      <span>{formatFlops(layer.flops)}</span>
                      <small>{layer.formula}</small>
                    </div>
                  ))}
              </div>
            </>
          ) : (
            <p className="analysis-note">
              {trace
                ? '这次 Trace 没有 FLOPs 估算（旧记录或失败的运行）。可重新运行 Trace。'
                : '运行一次前向 Trace 后，将按真实输入 shape 估算模块级 FLOPs。'}
            </p>
          )}
        </section>

        <section className="analysis-block" aria-labelledby="analysis-shapes-title">
          <div className="analysis-block__title">
            <span>
              <Box size={15} />
              <h3 id="analysis-shapes-title">执行步骤的维度 / dtype 变化</h3>
            </span>
            <em>MEASURED · leaf calls</em>
          </div>
          {shapeSteps.length === 0 ? (
            <p className="analysis-note">
              运行 Trace 后，这里按实际调用顺序列出每步的输入输出 Shape 与 dtype。
            </p>
          ) : (
            <div className="analysis-shape-list" data-analysis-shape-steps={shapeSteps.length}>
              {shapeSteps.map((event) => (
                <div key={event.event_id}>
                  <span>{String(event.sequence + 1).padStart(2, '0')}</span>
                  <strong title={event.module_path}>{event.module_path}</strong>
                  <code>{tensorSummary(event.inputs)}</code>
                  <b>→</b>
                  <code>{tensorSummary(event.outputs)}</code>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="analysis-block" aria-labelledby="analysis-attention-title">
          <div className="analysis-block__title">
            <span>
              <Activity size={15} />
              <h3 id="analysis-attention-title">Attention 热力图</h3>
            </span>
            <em>MEASURED · query × key</em>
          </div>
          {capturedAttention.length === 0 && attentionCandidates.length === 0 && (
            <p className="analysis-note">此模型没有名为 / 分类为 Attention 的模块。</p>
          )}
          {capturedAttention.length > 0 && selectedAttention && (
            <>
              <div className="analysis-attention-controls">
                <label>
                  <span>层</span>
                  <select
                    aria-label="Attention 层"
                    value={selectedAttention.node_id ?? selectedAttention.event_id}
                    onChange={(event) => {
                      setAttentionNodeId(event.target.value);
                      setAttentionHead(0);
                    }}
                  >
                    {capturedAttention.map((capture) => (
                      <option key={capture.event_id} value={capture.node_id ?? capture.event_id}>
                        {capture.module_path}
                        {capture.call_index > 1 ? ` #${capture.call_index}` : ''}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  <span>注意力头</span>
                  <select
                    aria-label="Attention 头"
                    value={safeHead}
                    onChange={(event) => setAttentionHead(Number(event.target.value))}
                  >
                    {selectedAttention.heads.map((head) => (
                      <option key={head.head_index} value={head.head_index}>
                        头 {head.head_index + 1}
                      </option>
                    ))}
                  </select>
                </label>
                <small>
                  sample {selectedAttention.sample_index} · Q {selectedAttention.query_length} · K{' '}
                  {selectedAttention.key_length} · {selectedAttention.num_heads} heads
                </small>
              </div>
              <div className="analysis-attention-view">
                <div
                  className="attention-heatmap-grid"
                  role="img"
                  aria-label={`Attention 热力图 ${selectedAttention.module_path} 头 ${safeHead + 1}`}
                  style={
                    {
                      gridTemplateColumns: `repeat(${Math.max(1, attentionMatrix[0]?.length ?? 1)}, 1fr)`,
                    } as CSSProperties
                  }
                >
                  {attentionMatrix.flatMap((row, rowIndex) =>
                    row.map((value, columnIndex) => (
                      <span
                        key={`${rowIndex}-${columnIndex}`}
                        title={`query ${rowIndex} → key ${columnIndex}: ${value.toFixed(4)}`}
                        style={{
                          backgroundColor: `rgba(72, 144, 255, ${(0.08 + Math.min(1, value) * 0.88).toFixed(3)})`,
                        }}
                      />
                    )),
                  )}
                </div>
                <div className="analysis-attention-caption">
                  <strong>{selectedAttention.module_path}</strong>
                  <span>query 方向：行 · key 方向：列</span>
                  <small>
                    权重范围 {Math.min(...attentionMatrix.flat()).toFixed(3)} –{' '}
                    {Math.max(...attentionMatrix.flat()).toFixed(3)}
                  </small>
                </div>
              </div>
            </>
          )}
          {unavailableAttention.length > 0 && (
            <div className="analysis-attention-unavailable" role="status">
              <strong>无法采集 Attention 权重的层</strong>
              {unavailableAttention.map((node) => (
                <span key={node.id}>
                  <code>{node.name}</code>
                  <em>
                    {attentionCandidatesById.has(node.id)
                      ? '该模块未返回 attention 概率张量'
                      : '未获得概率张量'}
                  </em>
                </span>
              ))}
            </div>
          )}
          {capturedAttention.length === 0 && attentionCandidates.length > 0 && (
            <p className="analysis-note">
              当前 Trace 中没有采集到 Attention 概率；请确认模块在 forward 中返回了 per-head 权重。
            </p>
          )}
        </section>

        <section className="analysis-block" aria-labelledby="analysis-activations-title">
          <div className="analysis-block__title">
            <span>
              <Activity size={15} />
              <h3 id="analysis-activations-title">真实中间层激活值</h3>
            </span>
            <em>MEASURED · 输出张量统计</em>
          </div>
          {activationRows.length === 0 ? (
            <p className="analysis-note">
              运行 Trace 后显示每个 leaf 模块输出的真实均值、方差、最小/最大值与前 24 个采样值。
            </p>
          ) : (
            <div
              className="analysis-activation-list"
              data-analysis-activations={activationRows.length}
            >
              {activationRows.map((event) => {
                const stats = event.outputs.find((tensor) => tensor.stats !== null)?.stats;
                if (!stats) return null;
                return (
                  <details key={event.event_id} className="analysis-activation-item">
                    <summary>
                      <span>{String(event.sequence + 1).padStart(2, '0')}</span>
                      <strong>{event.module_path}</strong>
                      <code>
                        {event.outputs[0].shape ? formatShape(event.outputs[0].shape) : '未知'}
                      </code>
                      <small>
                        {event.outputs[0].dtype} · mean {stats.mean?.toFixed(4) ?? '—'}
                      </small>
                    </summary>
                    <ActivationSummary stats={stats} />
                  </details>
                );
              })}
            </div>
          )}
          {embeddingEvent && embeddingOutput && embeddingVector.length > 0 && (
            <div className="analysis-embedding" aria-label="Embedding 特征向量">
              <div className="analysis-embedding__head">
                <span>特征向量 · Embedding</span>
                <code>
                  {embeddingEvent.module_path} · 输出 {formatShape(embeddingOutput.shape ?? null)}
                </code>
              </div>
              <div className="analysis-vector-cells">
                {embeddingVector.map((value, index) => (
                  <span
                    key={index}
                    title={`dim ${index}: ${value.toFixed(5)}`}
                    style={{
                      backgroundColor:
                        value >= 0
                          ? `rgba(61, 166, 255, ${(0.12 + Math.min(1, value) * 0.5).toFixed(3)})`
                          : `rgba(159, 111, 255, ${(0.12 + Math.min(1, Math.abs(value)) * 0.5).toFixed(3)})`,
                    }}
                  >
                    {value.toFixed(3)}
                  </span>
                ))}
              </div>
              <small>
                第一个样本的第一个 token 向量（前 {embeddingVector.length}{' '}
                维）；来自真实输出样本统计，不是嵌入权重。
              </small>
            </div>
          )}
          {trace && !embeddingEvent && (
            <p className="analysis-note">模型没有可用的 Embedding 模块输出样本。</p>
          )}
        </section>

        <section
          className="analysis-block analysis-report-summary"
          aria-labelledby="analysis-report-title"
        >
          <div className="analysis-block__title">
            <span>
              <Check size={15} />
              <h3 id="analysis-report-title">模型结构与性能报告</h3>
            </span>
            <em>REPORT · 估算 / 实测已分开</em>
          </div>
          <div className="analysis-report-grid">
            <div>
              <span>结构</span>
              <p>
                {ir.summary.node_count} 算子 · {ir.summary.module_count} 模块 ·{' '}
                {ir.summary.edge_count} 边 · {ir.summary.parameter_count} 参数张量
              </p>
            </div>
            <div>
              <span>估算 ESTIMATED</span>
              <p>
                {flops
                  ? `${formatFlops(flops.estimated_flops)} · ${flops.covered_events} covered calls · ${flops.uncovered_fx_ops.length + flops.uncovered_containers.length} 类未覆盖项`
                  : '尚无 FLOPs 估算'}
              </p>
            </div>
            <div>
              <span>实测 MEASURED</span>
              <p>
                {trace
                  ? `${trace.event_count} 次 hook 调用 · ${trace.duration_ms.toFixed(2)} ms · ${trace.mode} · ${trace.input_source}`
                  : '尚无 Trace'}
              </p>
            </div>
            <div>
              <span>可复现性</span>
              <p>
                {trace
                  ? `trace ${trace.id} · ${trace.created_at}`
                  : '运行 Trace 后可下载并离线回放'}
              </p>
            </div>
          </div>
          <button
            type="button"
            className="nv-button nv-button--ghost analysis-download-inline"
            onClick={downloadReport}
            disabled={!trace}
          >
            <Download size={14} /> 下载分析报告 JSON
          </button>
        </section>
      </div>
    </section>
  );
}
