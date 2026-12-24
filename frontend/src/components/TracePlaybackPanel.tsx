import {
  Activity,
  ArrowLeft,
  ChevronFirst,
  ChevronRight,
  ChevronsRight,
  CircleAlert,
  LoaderCircle,
  Pause,
  Play,
} from 'lucide-react';
import gsap from 'gsap';
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';

import { getModelTrace, listModelTraces, runModelTrace, toErrorMessage } from '../lib/api';
import { formatShape } from '../lib/format';
import { indexNodes } from '../lib/graph';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR } from '../types/model';
import type { TraceEvent, TraceRun, TraceSummary, TraceTensor } from '../types/trace';

interface TracePlaybackPanelProps {
  ir: ModelIR;
}

function formatTraceShape(tensor: TraceTensor | undefined): string {
  if (!tensor) return '—';
  return tensor.shape ? `[${tensor.shape.join(', ')}]` : '未知形状';
}

function formatMilliseconds(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—';
  if (value >= 100) return `${value.toFixed(0)} ms`;
  return `${value.toFixed(2)} ms`;
}

function formatTraceTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
}

function traceSummaryLabel(summary: TraceSummary): string {
  const status = summary.status === 'completed' ? '' : ' · 失败';
  return `${formatTraceTime(summary.created_at)} · ${summary.event_count} 次调用 · ${formatMilliseconds(summary.duration_ms)}${status}`;
}

function TensorObservationList({ title, tensors }: { title: string; tensors: TraceTensor[] }) {
  return (
    <section className="trace-observations">
      <h4>
        {title} <span>{tensors.length}</span>
      </h4>
      {tensors.length === 0 ? (
        <p className="trace-none">无张量观测</p>
      ) : (
        <div className="trace-observation-list">
          {tensors.map((tensor) => (
            <div className="trace-observation" key={tensor.tensor_ref}>
              <code className="trace-observation__ref">{tensor.tensor_ref}</code>
              <span className="trace-observation__dtype">{tensor.dtype}</span>
              <code className="trace-observation__shape">{formatTraceShape(tensor)}</code>
              <small title={tensor.numel === null ? undefined : `${tensor.numel} 个元素`}>
                {tensor.numel === null ? '' : `${tensor.numel} elems`}
              </small>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function readStaticOutputs(ir: ModelIR, event: TraceEvent | null) {
  if (!event?.node_id) return [];
  return ir.nodes.find((node) => node.id === event.node_id)?.outputs ?? [];
}

function shapesAgree(event: TraceEvent | null, ir: ModelIR): boolean | null {
  if (!event) return null;
  const staticOutputs = readStaticOutputs(ir, event);
  if (staticOutputs.length === 0 || event.outputs.length === 0) return null;
  const staticShape = staticOutputs[0].shape;
  const runtimeShape = event.outputs[0].shape;
  if (staticShape === null || runtimeShape === null) return null;
  return (
    JSON.stringify(staticShape) === JSON.stringify(runtimeShape) &&
    staticOutputs[0].dtype === event.outputs[0].dtype
  );
}

export function TracePlaybackPanel({ ir }: TracePlaybackPanelProps) {
  const selectNode = useWorkspaceStore((state) => state.selectNode);
  const byId = useMemo(() => indexNodes(ir), [ir]);

  const [summaries, setSummaries] = useState<TraceSummary[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [loadingTraceId, setLoadingTraceId] = useState<string | null>(null);
  const [trace, setTrace] = useState<TraceRun | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  const timelineRef = useRef<gsap.core.Timeline | null>(null);
  const speedRef = useRef(speed);

  useEffect(() => {
    speedRef.current = speed;
    timelineRef.current?.timeScale(speed);
  }, [speed]);

  const openTrace = useCallback(
    async (traceId: string) => {
      setLoadingTraceId(traceId);
      setError(null);
      setPlaying(false);
      timelineRef.current?.pause();
      try {
        const loaded = await getModelTrace(ir.model_id, traceId);
        setTrace(loaded);
        setIndex(0);
      } catch (caught) {
        setError(toErrorMessage(caught));
      } finally {
        setLoadingTraceId(null);
      }
    },
    [ir.model_id],
  );

  useEffect(() => {
    let cancelled = false;
    async function loadTraceList() {
      try {
        const listing = await listModelTraces(ir.model_id);
        if (cancelled) return;
        setSummaries(listing.items);
        if (listing.items.length > 0) {
          await openTrace(listing.items[0].id);
        }
      } catch (caught) {
        if (!cancelled) setError(toErrorMessage(caught));
      } finally {
        if (!cancelled) setListLoading(false);
      }
    }
    void loadTraceList();
    return () => {
      cancelled = true;
    };
  }, [ir.model_id, openTrace]);

  // A single GSAP timeline per loaded trace drives the active invocation.
  useEffect(() => {
    timelineRef.current?.kill();
    timelineRef.current = null;
    if (!trace || trace.status !== 'completed' || trace.events.length < 2) return;
    const lastIndex = trace.events.length - 1;
    const progress = { value: 0 };
    const timeline = gsap.timeline({
      paused: true,
      onUpdate: () => {
        const next = Math.min(lastIndex, Math.max(0, Math.round(progress.value)));
        setIndex((current) => (current === next ? current : next));
      },
      onComplete: () => setPlaying(false),
    });
    timeline.to(progress, {
      value: lastIndex,
      duration: Math.max(2.2, trace.events.length * 0.68),
      ease: 'none',
    });
    timeline.timeScale(speedRef.current);
    timelineRef.current = timeline;
    return () => {
      timeline.kill();
      if (timelineRef.current === timeline) timelineRef.current = null;
    };
  }, [trace]);

  // Keep the existing canvas / module-detail selection in sync with playback.
  useEffect(() => {
    const event = trace?.events[index];
    if (event?.node_id) selectNode(event.node_id);
  }, [index, selectNode, trace]);

  const currentEvent = trace?.events[index] ?? null;
  const staticNode = currentEvent?.node_id ? byId.get(currentEvent.node_id) : undefined;
  const staticOutput = staticNode?.outputs[0];
  const runtimeOutput = currentEvent?.outputs[0];
  const outputAgreement = shapesAgree(currentEvent, ir);
  const lastIndex = trace ? Math.max(0, trace.events.length - 1) : 0;
  const progress = lastIndex > 0 ? (index / lastIndex) * 100 : 0;

  async function handleRun() {
    if (running) return;
    setRunning(true);
    setError(null);
    setPlaying(false);
    timelineRef.current?.pause();
    try {
      const created = await runModelTrace(ir.model_id);
      setTrace(created);
      setIndex(0);
      const listing = await listModelTraces(ir.model_id);
      setSummaries(listing.items);
    } catch (caught) {
      setError(toErrorMessage(caught));
    } finally {
      setRunning(false);
    }
  }

  function seekTo(next: number) {
    if (!trace) return;
    const target = Math.max(0, Math.min(lastIndex, next));
    const timeline = timelineRef.current;
    timeline?.pause();
    if (timeline && lastIndex > 0) timeline.progress(target / lastIndex);
    setPlaying(false);
    setIndex(target);
  }

  function togglePlay() {
    if (!trace || trace.status !== 'completed' || trace.events.length < 2) return;
    const timeline = timelineRef.current;
    if (!timeline) return;
    if (playing) {
      timeline.pause();
      setPlaying(false);
      return;
    }
    if (index >= lastIndex) {
      timeline.restart();
      setIndex(0);
    } else {
      timeline.play();
    }
    setPlaying(true);
  }

  return (
    <section
      className="trace-panel"
      aria-labelledby="trace-panel-title"
      data-trace-id={trace?.id ?? ''}
      data-trace-index={String(index)}
      data-trace-event-count={String(trace?.events.length ?? 0)}
    >
      <header className="trace-panel__heading">
        <div>
          <span className="nv-kicker">
            <i />
            EXECUTION TRACE · FORWARD HOOKS
          </span>
          <h2 id="trace-panel-title">动态演示</h2>
          <p>用真实 Forward Hooks 记录模块调用、Shape、dtype 与耗时；回放只读取已保存的 Trace。</p>
        </div>
        <div className="trace-panel__actions">
          <label className="trace-history">
            <span>历史 Trace</span>
            <select
              aria-label="历史 Trace"
              value={trace?.id ?? ''}
              disabled={summaries.length === 0 || listLoading || loadingTraceId !== null}
              onChange={(event) => void openTrace(event.target.value)}
            >
              {summaries.length === 0 && <option value="">暂无记录</option>}
              {summaries.map((summary) => (
                <option key={summary.id} value={summary.id}>
                  {traceSummaryLabel(summary)}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="nv-button nv-button--primary trace-run-button"
            onClick={() => void handleRun()}
            disabled={running || loadingTraceId !== null}
          >
            {running ? (
              <>
                <LoaderCircle size={15} className="spin" /> 前向执行中…
              </>
            ) : (
              <>
                <Activity size={15} /> 运行前向 Trace
              </>
            )}
          </button>
        </div>
      </header>

      {error && (
        <div className="trace-error" role="alert">
          <CircleAlert size={14} />
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)} aria-label="关闭 Trace 错误">
            ×
          </button>
        </div>
      )}

      {trace?.status === 'failed' && (
        <div className="trace-error" role="alert">
          <CircleAlert size={14} />
          <span>这次前向执行失败：{trace.error ?? '未知错误'}</span>
        </div>
      )}

      {!trace && (
        <div className="trace-empty">
          {listLoading ? (
            <>
              <LoaderCircle size={20} className="spin" />
              <strong>正在读取历史 Trace…</strong>
            </>
          ) : (
            <>
              <span className="trace-empty__glyph">
                <Activity size={26} />
              </span>
              <strong>尚未采集真实前向 Trace</strong>
              <p>
                点击「运行前向 Trace」在隔离 worker 中执行一次 inference 前向。这里只保存
                Shape、dtype、调用顺序与耗时，不保存张量值。
              </p>
              <small>也可以先用底部「结构演示」查看按 IR 推导的流程。</small>
            </>
          )}
        </div>
      )}

      {trace && (
        <div className="trace-content">
          <div className="trace-meta">
            <span>
              <b>TRACE</b> {trace.id}
            </span>
            <span>
              <b>MODEL</b> {trace.model_name} · {trace.model_version}
            </span>
            <span>
              <b>MODE</b> {trace.mode}
            </span>
            <span>
              <b>INPUT</b> {trace.input_source}
            </span>
            <span>
              <b>CALLS</b> {trace.event_count}
            </span>
            <span>
              <b>TOTAL</b> {formatMilliseconds(trace.duration_ms)}
            </span>
          </div>

          <div className="trace-inputs" aria-label="本次运行输入">
            <span>运行输入</span>
            {trace.inputs.map((tensor) => (
              <code key={tensor.tensor_ref} title={tensor.tensor_ref}>
                {tensor.name ?? tensor.tensor_ref} · {tensor.dtype} · {formatTraceShape(tensor)}
              </code>
            ))}
          </div>

          {trace.warnings.length > 0 && (
            <div className="trace-warnings">
              {trace.warnings.map((warning) => (
                <span key={`${warning.code}:${warning.message}`}>{warning.message}</span>
              ))}
            </div>
          )}

          {trace.status === 'completed' && (
            <div className="trace-body">
              <div className="trace-timeline-panel">
                <div className="trace-transport">
                  <button
                    type="button"
                    aria-label="Trace 回到第一步"
                    title="Trace 回到第一步"
                    onClick={() => seekTo(0)}
                    disabled={lastIndex === 0}
                  >
                    <ChevronFirst size={16} />
                  </button>
                  <button
                    type="button"
                    aria-label="Trace 上一步"
                    title="Trace 上一步"
                    onClick={() => seekTo(index - 1)}
                    disabled={index === 0}
                  >
                    <ArrowLeft size={15} />
                  </button>
                  <button
                    type="button"
                    className="trace-transport__play"
                    aria-label={playing ? '暂停 Trace 回放' : '播放 Trace 回放'}
                    title={playing ? '暂停 Trace 回放' : '播放 Trace 回放'}
                    onClick={togglePlay}
                    disabled={lastIndex === 0}
                  >
                    {playing ? (
                      <Pause size={15} fill="currentColor" />
                    ) : (
                      <Play size={15} fill="currentColor" />
                    )}
                  </button>
                  <button
                    type="button"
                    aria-label="Trace 下一步"
                    title="Trace 下一步"
                    onClick={() => seekTo(index + 1)}
                    disabled={index >= lastIndex}
                  >
                    <ChevronRight size={16} />
                  </button>
                  <button
                    type="button"
                    aria-label="Trace 跳到最后一步"
                    title="Trace 跳到最后一步"
                    onClick={() => seekTo(lastIndex)}
                    disabled={lastIndex === 0}
                  >
                    <ChevronsRight size={16} />
                  </button>
                  <input
                    type="range"
                    className="trace-range"
                    aria-label="Trace 播放进度"
                    min={0}
                    max={lastIndex}
                    step={1}
                    value={index}
                    onChange={(event) => seekTo(Number(event.target.value))}
                    style={{ ['--trace-progress' as string]: `${progress}%` }}
                  />
                  <span className="trace-step-count">
                    {index + 1} / {trace.events.length}
                  </span>
                  <select
                    className="trace-speed"
                    aria-label="Trace 回放速度"
                    value={speed}
                    onChange={(event) => setSpeed(Number(event.target.value))}
                  >
                    <option value={0.5}>0.5×</option>
                    <option value={1}>1.0×</option>
                    <option value={1.5}>1.5×</option>
                    <option value={2}>2.0×</option>
                  </select>
                </div>

                <div
                  className="trace-progress-track"
                  role="progressbar"
                  aria-label="Trace 时间轴进度"
                  aria-valuemin={0}
                  aria-valuemax={lastIndex}
                  aria-valuenow={index}
                >
                  <span style={{ width: `${progress}%` } as CSSProperties} />
                </div>

                <div className="trace-event-list" aria-label="Trace 调用顺序">
                  {trace.events.map((event, eventIndex) => (
                    <button
                      type="button"
                      key={event.event_id}
                      className={`trace-event${eventIndex === index ? ' is-active' : ''} ${
                        eventIndex < index ? 'is-past' : ''
                      }`}
                      onClick={() => seekTo(eventIndex)}
                      aria-label={`跳到第 ${eventIndex + 1} 次调用 ${event.module_path}`}
                      aria-current={eventIndex === index ? 'step' : undefined}
                      data-trace-event-index={eventIndex}
                    >
                      <span className="trace-event__seq">
                        {String(eventIndex + 1).padStart(2, '0')}
                      </span>
                      <span className="trace-event__copy">
                        <strong>{event.module_path}</strong>
                        <small>
                          {event.module_class} · call #{event.call_index}
                          {event.call_index > 1 ? ' · 重复调用' : ''}
                        </small>
                      </span>
                      <span className="trace-event__duration">
                        {formatMilliseconds(event.duration_ms)}
                      </span>
                    </button>
                  ))}
                </div>
              </div>

              <aside className="trace-call-detail" aria-label="这次调用的真实输入输出信息">
                {currentEvent ? (
                  <>
                    <div className="trace-call-detail__head">
                      <span>
                        第 {index + 1} 次调用 / {trace.events.length}
                      </span>
                      <strong title={currentEvent.module_path}>{currentEvent.module_path}</strong>
                      <code>
                        {currentEvent.module_class} · call #{currentEvent.call_index}
                      </code>
                      <code>{currentEvent.call_key}</code>
                    </div>
                    <div className="trace-call-timing">
                      <span>开始 {formatMilliseconds(currentEvent.start_ms)}</span>
                      <span>耗时 {formatMilliseconds(currentEvent.duration_ms)}</span>
                      <span>{currentEvent.is_leaf ? '叶模块' : '容器调用'}</span>
                    </div>
                    <div className="trace-compare">
                      <div>
                        <span>STATIC MODEL IR</span>
                        <p>
                          输出 {formatShape(staticOutput?.shape ?? null)}{' '}
                          <code>{staticOutput?.dtype ?? 'unknown'}</code>
                        </p>
                      </div>
                      <div className="is-runtime">
                        <span>REAL RUN · 本次调用</span>
                        <p>
                          输出 {formatTraceShape(runtimeOutput)}{' '}
                          <code>{runtimeOutput?.dtype ?? 'unknown'}</code>
                        </p>
                      </div>
                    </div>
                    {outputAgreement !== null && (
                      <p
                        className={`trace-agreement${outputAgreement ? ' is-match' : ' is-mismatch'}`}
                      >
                        {outputAgreement
                          ? '静态输出与真实运行 shape / dtype 一致'
                          : '静态输出与真实运行存在差异'}
                      </p>
                    )}
                    <TensorObservationList title="真实输入张量" tensors={currentEvent.inputs} />
                    <TensorObservationList title="真实输出张量" tensors={currentEvent.outputs} />
                    {currentEvent.parent_event_id && (
                      <p className="trace-parent">
                        父调用 <code>{currentEvent.parent_event_id}</code>
                      </p>
                    )}
                  </>
                ) : (
                  <p className="trace-none">选择左侧一次调用查看详情。</p>
                )}
              </aside>
            </div>
          )}

          {listLoading && (
            <div className="trace-loading">
              <LoaderCircle size={14} className="spin" /> 正在读取历史 Trace…
            </div>
          )}
        </div>
      )}
    </section>
  );
}
