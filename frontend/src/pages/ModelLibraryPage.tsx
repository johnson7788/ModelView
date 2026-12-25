import { ArrowUpRight, Database, Globe2, RefreshCw, Search, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { ModelCard } from '../components/ModelCard';
import { ArchitectureHubPanel } from '../components/ArchitectureHubPanel';
import { ExampleShelf } from '../components/ExampleShelf';
import { PyTorchUploadPanel } from '../components/PyTorchUploadPanel';
import { UploadPanel, type UploadState } from '../components/UploadPanel';
import {
  deleteModel,
  listModels,
  parseModel,
  toErrorMessage,
  uploadModel,
  uploadPytorchModel,
} from '../lib/api';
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
  const [searchParams] = useSearchParams();
  const query = (searchParams.get('q') ?? '').trim();
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyModelId, setBusyModelId] = useState<string | null>(null);
  const [uploadState, setUploadState] = useState<UploadState>({ phase: 'idle' });
  const [importMode, setImportMode] = useState<'onnx' | 'pytorch' | 'architecture'>('onnx');
  const uploadColumnRef = useRef<HTMLDivElement>(null);

  function openHubImport() {
    setImportMode('architecture');
    setUploadState({ phase: 'idle' });
    window.requestAnimationFrame(() => {
      uploadColumnRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }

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

  const filteredModels = useMemo(() => {
    if (!query) return models;
    const needle = query.toLowerCase();
    return models.filter((model) =>
      [model.name, model.original_filename, model.format, model.version]
        .join(' ')
        .toLowerCase()
        .includes(needle),
    );
  }, [models, query]);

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

  const handlePytorchUpload = useCallback(
    async (
      code: File,
      name: string,
      version: string,
      config: File | null,
      weights: File | null,
    ): Promise<boolean> => {
      setNotice(null);
      setUploadState({ phase: 'uploading', filename: code.name });
      try {
        const record = await uploadPytorchModel(code, name, version, config, weights);
        setUploadState({ phase: 'parsing', filename: code.name, modelId: record.id });
        await parseModel(record.id);
        await refreshModels();
        return true;
      } catch (error) {
        setUploadState({
          phase: 'error',
          filename: code.name,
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
      <main className="nv-library-page nv-library-page--loading">
        <div className="nv-library-loading">
          <span />
          <p>正在读取模型档案…</p>
          <small>MODELVIEW STUDIO / LOCAL INDEX</small>
        </div>
      </main>
    );
  }

  return (
    <main className="nv-library-page">
      <header className="nv-library-hero">
        <div className="nv-library-hero__copy">
          <span className="nv-kicker">
            <i />
            MODEL ARCHIVE / NEON WORKBENCH
          </span>
          <h1 id="library-title">
            模型探索<span>.</span>
          </h1>
          <p>
            导入 ONNX 或 PyTorch 模型，在霓虹结构工作台中查看层级、张量、参数和算子连接；
            也可以从下方内置示例一键开始，或从 Hugging Face / ModelScope 仅凭配置查看大模型架构。
          </p>
          <div className="nv-library-hero__actions">
            <button type="button" className="nv-hub-cta" onClick={openHubImport}>
              <Globe2 size={15} /> 从 Hub 导入架构
              <small>只读 config.json，不下载权重</small>
            </button>
          </div>
        </div>
        <div className="nv-hero-stats" aria-label="模型库统计">
          <div>
            <strong>{String(models.length).padStart(2, '0')}</strong>
            <span>模型档案</span>
          </div>
          <div>
            <strong>{String(stats.operatorCount).padStart(2, '0')}</strong>
            <span>已解析算子</span>
          </div>
          <div>
            <strong>{formatCompactNumber(stats.parameterCount)}</strong>
            <span>覆盖参数</span>
          </div>
          <div>
            <strong>{stats.moduleCount}</strong>
            <span>结构模块</span>
          </div>
        </div>
      </header>

      <ExampleShelf />

      <div className="nv-library-grid">
        <section className="nv-panel nv-collection" aria-labelledby="collection-title">
          <div className="nv-collection__heading">
            <div>
              <span className="nv-kicker">
                <i />
                MODEL ARCHIVE
              </span>
              <h2 id="collection-title">{query ? `“${query}” 的搜索结果` : '已导入的模型'}</h2>
            </div>
            {query ? (
              <Link to="/library" className="nv-filter-chip">
                <Search size={13} />
                {filteredModels.length} 个结果
                <X size={13} />
              </Link>
            ) : (
              <span className="nv-collection__count">
                <strong>{String(filteredModels.length).padStart(2, '0')}</strong> MODELS
              </span>
            )}
          </div>

          {notice && (
            <div className="nv-inline-alert" role="alert">
              <span>{notice}</span>
              <button type="button" onClick={() => setNotice(null)} aria-label="关闭提示">
                <X size={14} />
              </button>
            </div>
          )}

          {loadError && (
            <div className="nv-inline-alert nv-inline-alert--error" role="alert">
              <span>
                <strong>模型库暂时不可用。</strong> {loadError}
              </span>
              <button
                type="button"
                onClick={() => {
                  setLoading(true);
                  void refreshModels();
                }}
              >
                <RefreshCw size={13} /> 重试
              </button>
            </div>
          )}

          {filteredModels.length === 0 ? (
            <div className="nv-library-empty">
              <span className="nv-library-empty__art" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              <div>
                <span className="nv-kicker">
                  <i />
                  {query ? 'NO MATCH' : 'EMPTY ARCHIVE'}
                </span>
                <h3>{query ? '没有匹配的模型。' : '还没有模型结构。'}</h3>
                <p>
                  {query
                    ? '换一个关键词，或清除筛选查看全部模型。'
                    : '从上方载入一个内置示例，或在右侧导入 ONNX / PyTorch 模型。'}
                </p>
                {query ? (
                  <Link to="/library" className="nv-text-link">
                    查看全部模型 <ArrowUpRight size={14} />
                  </Link>
                ) : (
                  <a href="#upload-title" className="nv-text-link">
                    导入第一个模型 <ArrowUpRight size={14} />
                  </a>
                )}
              </div>
            </div>
          ) : (
            <div className="model-grid">
              {filteredModels.map((model, index) => (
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

        <div className="nv-import-column" ref={uploadColumnRef}>
          <div className="nv-import-tabs" role="tablist" aria-label="导入格式">
            <button
              type="button"
              role="tab"
              aria-selected={importMode === 'onnx'}
              className={importMode === 'onnx' ? 'is-active' : ''}
              onClick={() => {
                setImportMode('onnx');
                setUploadState({ phase: 'idle' });
              }}
            >
              ONNX
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={importMode === 'pytorch'}
              className={importMode === 'pytorch' ? 'is-active' : ''}
              onClick={() => {
                setImportMode('pytorch');
                setUploadState({ phase: 'idle' });
              }}
            >
              PyTorch / Safetensors
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={importMode === 'architecture'}
              className={importMode === 'architecture' ? 'is-active' : ''}
              title="只读取 config.json 和可选索引，不下载权重"
              onClick={() => {
                setImportMode('architecture');
                setUploadState({ phase: 'idle' });
              }}
            >
              Hub 架构
            </button>
          </div>
          {importMode === 'architecture' ? (
            <ArchitectureHubPanel />
          ) : importMode === 'onnx' ? (
            <UploadPanel state={displayedUploadState} onUpload={handleUpload} />
          ) : (
            <PyTorchUploadPanel state={displayedUploadState} onUpload={handlePytorchUpload} />
          )}
        </div>
      </div>

      <footer className="nv-library-footer">
        <span>
          <Database size={13} /> LOCAL WORKSPACE · 数据仅保存在当前服务
        </span>
        <span>MODELVIEW STUDIO / V0.2</span>
      </footer>
    </main>
  );
}
