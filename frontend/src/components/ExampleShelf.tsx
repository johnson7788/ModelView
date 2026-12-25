import { ArrowUpRight, Box, LoaderCircle, Plus, Sparkles } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { importExample, listExamples, parseModel, toErrorMessage } from '../lib/api';
import { formatCompactNumber, formatInteger } from '../lib/format';
import type { ExampleSummary } from '../types/model';
import { LibrarySection } from './LibrarySection';

function exampleActionLabel(example: ExampleSummary): string {
  if (example.imported_model_id && example.imported_parse_status === 'parsed') return '打开示例';
  if (example.imported_parse_status === 'failed') return '重试并打开';
  if (example.imported_parse_status === 'parsing') return '查看解析中';
  if (example.imported_parse_status === 'uploaded') return '继续解析并打开';
  return '载入并查看';
}

interface ExampleShelfProps {
  open: boolean;
  onToggle: () => void;
}

export function ExampleShelf({ open, onToggle }: ExampleShelfProps) {
  const navigate = useNavigate();
  const [examples, setExamples] = useState<ExampleSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [busySlug, setBusySlug] = useState<string | null>(null);

  const loadExamples = useCallback(async () => {
    try {
      const response = await listExamples();
      setExamples(response.items);
      setError(null);
    } catch (caught) {
      setError(toErrorMessage(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    // Initial catalog load synchronizes React with the backend example list.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadExamples();
  }, [loadExamples]);

  async function loadAndOpen(example: ExampleSummary) {
    if (busySlug) return;
    setBusySlug(example.slug);
    setError(null);
    try {
      const record = await importExample(example.slug);
      if (record.parse_status === 'uploaded' || record.parse_status === 'failed') {
        await parseModel(record.id);
      }
      navigate(`/models/${record.id}`);
    } catch (caught) {
      setError(toErrorMessage(caught));
      setBusySlug(null);
    }
  }

  return (
    <LibrarySection
      id="example-shelf"
      kicker="BUILT-IN EXAMPLES"
      title="内置示例模型"
      description="不用准备文件：点一下就能载入、解析并打开。示例随项目内置，可反复载入。"
      open={open}
      onToggle={onToggle}
      className="nv-example-shelf"
      meta={
        <span className="nv-example-shelf__hint">
          <Sparkles size={13} /> {examples.length || 7} 个 · 无需上传
        </span>
      }
    >
      {error && (
        <div className="nv-inline-alert" role="alert">
          <span>示例库暂时不可用：{error}</span>
          <button
            type="button"
            onClick={() => {
              setLoading(true);
              void loadExamples();
            }}
          >
            <LoaderCircle size={13} className={loading ? 'spin' : ''} /> 重试
          </button>
        </div>
      )}

      {loading ? (
        <div className="nv-example-loading">
          <LoaderCircle size={16} className="spin" /> 正在读取内置示例…
        </div>
      ) : (
        <div className="nv-example-grid">
          {examples.map((example, index) => {
            const busy = busySlug === example.slug;
            return (
              <article
                key={example.slug}
                className={`nv-example-card nv-example-card--${example.format}`}
                data-example-slug={example.slug}
              >
                <header>
                  <span className="nv-example-card__format">
                    {example.format === 'onnx' ? <Box size={11} /> : <Sparkles size={11} />}
                    {example.format.toUpperCase()}
                  </span>
                  <span className="nv-example-card__index">
                    EXAMPLE / {String(index + 1).padStart(2, '0')}
                  </span>
                </header>
                <h3>
                  {example.name} <span>{example.version}</span>
                </h3>
                <p>{example.description}</p>
                <div className="nv-example-card__metrics">
                  <span title={`${formatInteger(example.summary.node_count)} 个算子`}>
                    <strong>{example.summary.node_count}</strong> 算子
                  </span>
                  <span>
                    <strong>{example.summary.module_count}</strong> 模块
                  </span>
                  <span title={`${formatInteger(example.summary.total_parameters)} 个参数`}>
                    <strong>{formatCompactNumber(example.summary.total_parameters)}</strong> 参数
                  </span>
                  {example.trace_supported && <em>TRACE</em>}
                </div>
                <div className="nv-example-card__highlights">
                  {example.highlights.map((highlight) => (
                    <span key={highlight}>{highlight}</span>
                  ))}
                </div>
                <button
                  type="button"
                  className="nv-example-card__action"
                  onClick={() => void loadAndOpen(example)}
                  disabled={busySlug !== null}
                  aria-label={`${exampleActionLabel(example)}：${example.name} ${example.version}`}
                >
                  {busy ? (
                    <>
                      <LoaderCircle size={14} className="spin" /> 正在载入…
                    </>
                  ) : example.imported_model_id ? (
                    <>
                      {exampleActionLabel(example)} <ArrowUpRight size={14} />
                    </>
                  ) : (
                    <>
                      <Plus size={14} /> 载入并查看
                    </>
                  )}
                </button>
              </article>
            );
          })}
        </div>
      )}
    </LibrarySection>
  );
}
