import { ArrowRight, ArrowUpRight, Database, RefreshCw, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';

import { ModelCard } from '../components/ModelCard';
import { UploadPanel, type UploadState } from '../components/UploadPanel';
import { deleteModel, listModels, parseModel, toErrorMessage, uploadModel } from '../lib/api';
import { formatCompactNumber } from '../lib/format';
import type { ModelRecord } from '../types/model';

function resolveUploadState(state: UploadState, models: ModelRecord[]): UploadState {
  if (state.phase !== 'parsing' || !state.modelId) return state;
  const record = models.find((item) => item.id === state.modelId);
  if (record?.parse_status === 'parsed') {
    return { ...state, phase: 'success', message: undefined };
  }
  if (record?.parse_status === 'failed') {
    return {
      ...state,
      phase: 'error',
      message: record.parse_error?.message ?? '模型解析失败，请重试。',
    };
  }
  return state;
}

export function ModelLibraryPage() {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [uploadState, setUploadState] = useState<UploadState>({ phase: 'idle' });

  const refreshModels = useCallback(async () => {
    try {
      const response = await listModels();
      setModels(response.items);
      setLoadError(null);
    } catch (error) {
      setLoadError(toErrorMessage(error));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    // Initial data load synchronizes React state with the backend.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refreshModels();
  }, [refreshModels]);

  const hasParsing = models.some((model) => model.parse_status === 'parsing');
  useEffect(() => {
    if (!hasParsing) return;
    const timer = window.setInterval(() => {
      void refreshModels();
    }, 800);
    return () => window.clearInterval(timer);
  }, [hasParsing, refreshModels]);

  const stats = useMemo(() => {
    const parsed = models.filter((model) => model.parse_status === 'parsed');
    const moduleCount = parsed.reduce(
      (total, model) => total + (model.summary?.module_count ?? 0),
      0,
    );
    const parameterCount = parsed.reduce(
      (total, model) => total + (model.summary?.total_parameters ?? 0),
      0,
    );
    const operatorCount = parsed.reduce(
      (total, model) => total + (model.summary?.node_count ?? 0),
      0,
    );
    return { parsedCount: parsed.length, moduleCount, parameterCount, operatorCount };
  }, [models]);

  const displayedUploadState = useMemo(
    () => resolveUploadState(uploadState, models),
    [uploadState, models],
  );

  const handleUpload = useCallback(
    async (file: File, name: string, version: string): Promise<boolean> => {
      setNotice(null);
      setUploadState({ phase: 'uploading', filename: file.name });
      try {
        const record = await uploadModel(file, name, version);
        setUploadState({ phase: 'parsing', filename: file.name, modelId: record.id });
        await parseModel(record.id);
        await refreshModels();
        return true;
      } catch (error) {
        setUploadState({
          phase: 'error',
          filename: file.name,
          message: toErrorMessage(error),
        });
        await refreshModels();
        return false;
      }
    },
    [refreshModels],
  );

  const handleParse = useCallback(
    async (modelId: string) => {
      setNotice(null);
      setBusyModelId(modelId);
      try {
        await parseModel(modelId);
        await refreshModels();
      } catch (error) {
        setNotice(toErrorMessage(error));
      } finally {
        setBusyModelId(null);
      }
    },
    [refreshModels],
  );

  const handleDelete = useCallback(async (modelId: string) => {
    setNotice(null);
    setBusyModelId(modelId);
    try {
      await deleteModel(modelId);
      setModels((current) => current.filter((model) => model.id !== modelId));
      setUploadState((current) => (current.modelId === modelId ? { phase: 'idle' } : current));
    } catch (error) {
      setNotice(toErrorMessage(error));
    } finally {
      setBusyModelId(null);
    }
  }, []);

  if (loading && models.length === 0 && !loadError) {
    return (
      <main className="library-shell library-shell--loading">
        <div className="library-loading">
          <span className="library-loading__line" />
          <p>正在读取模型档案…</p>
          <span className="library-loading__caption">MODELVIEW STUDIO / LOCAL INDEX</span>
        </div>
      </main>
    );
  }

  return (
    <main className="library-shell">
      <section className="library-hero" aria-labelledby="library-title">
        <div className="hero-copy">
          <div className="eyebrow">
            <span className="eyebrow__index">001</span>
            MODEL OBSERVATORY
            <span className="eyebrow__rule" />
            <span className="eyebrow__aside">V0.1 / STRUCTURE</span>
          </div>

          <h1 id="library-title">
            看见模型，
            <br />
            <em>不止文件。</em>
          </h1>

          <p className="hero-lead">
            把一次 ONNX 解析变成可查询、可拆解、可定位的 2D 结构场景。
            从输入张量到预测头，每一层都回到真实节点与连接。
          </p>

          <div className="hero-stats" aria-label="模型库统计">
            <div className="hero-stat">
              <span className="hero-stat__value">{String(models.length).padStart(2, '0')}</span>
              <span className="hero-stat__label">模型档案</span>
            </div>
            <div className="hero-stat">
              <span className="hero-stat__value">
                {String(stats.operatorCount).padStart(2, '0')}
              </span>
              <span className="hero-stat__label">已解析算子</span>
            </div>
            <div className="hero-stat">
              <span className="hero-stat__value">{formatCompactNumber(stats.parameterCount)}</span>
              <span className="hero-stat__label">
                覆盖参数
                {stats.parameterCount > 0 && (
                  <span className="hero-stat__sub"> / {stats.moduleCount} MODULES</span>
                )}
              </span>
            </div>
          </div>

          <div className="hero-pipeline" aria-label="V0.1 数据链路">
            <span>ONNX</span>
            <ArrowRight size={14} />
            <span>MODEL IR</span>
            <ArrowRight size={14} />
            <span className="is-active">2D GRAPH</span>
            <span className="hero-pipeline__next">3D · 计算回放 · 分析 →</span>
          </div>
        </div>

        <UploadPanel state={displayedUploadState} onUpload={handleUpload} />
      </section>

      <section className="library-collection" aria-labelledby="collection-title">
        <div className="collection-heading">
          <div>
            <div className="eyebrow eyebrow--tight">
              <span className="eyebrow__index">02</span>
              模型档案 / MODEL ARCHIVE
            </div>
            <h2 id="collection-title">已导入的模型</h2>
          </div>
          <div className="collection-count">
            <span>{String(models.length).padStart(2, '0')}</span>
            <small>ENTRIES</small>
          </div>
        </div>

        {notice && (
          <div className="inline-alert" role="alert">
            <span>{notice}</span>
            <button
              type="button"
              className="icon-button icon-button--subtle"
              onClick={() => setNotice(null)}
              aria-label="关闭提示"
            >
              <X size={15} />
            </button>
          </div>
        )}

        {loadError && (
          <div className="inline-alert inline-alert--error" role="alert">
            <span>
              <strong>模型库暂时不可用。</strong> {loadError}
            </span>
            <button
              type="button"
              className="text-button"
              onClick={() => {
                setLoading(true);
                void refreshModels();
              }}
            >
              <RefreshCw size={13} /> 重试
            </button>
          </div>
        )}

        {models.length === 0 ? (
          <div className="empty-collection">
            <div className="empty-collection__diagram" aria-hidden="true">
              <span className="ghost-node ghost-node--a">INPUT</span>
              <span className="ghost-line ghost-line--a" />
              <span className="ghost-node ghost-node--b">ATTENTION</span>
              <span className="ghost-line ghost-line--b" />
              <span className="ghost-node ghost-node--c">OUTPUT</span>
            </div>
            <div className="empty-collection__copy">
              <span className="eyebrow eyebrow--tight">EMPTY ARCHIVE / 000</span>
              <h3>这里还没有结构。</h3>
              <p>
                上传一个带 Attention 子图的 ONNX 模型开始探索。也可以先用示例模型验证整条链路：
                <code>examples/transformer/transformer_demo.onnx</code>
              </p>
              <a className="text-link" href="#upload-title">
                从上方导入第一个模型 <ArrowUpRight size={14} />
              </a>
            </div>
          </div>
        ) : (
          <div className="model-grid">
            {models.map((model, index) => (
              <ModelCard
                key={model.id}
                record={model}
                index={index}
                busy={busyModelId === model.id || model.parse_status === 'parsing'}
                onParse={(id) => void handleParse(id)}
                onDelete={(id) => void handleDelete(id)}
              />
            ))}
          </div>
        )}
      </section>

      <footer className="library-footer">
        <span>
          <Database size={13} /> LOCAL WORKSPACE · 数据仅保存在当前服务
        </span>
        <span>MODELVIEW STUDIO / 2026</span>
      </footer>
    </main>
  );
}
