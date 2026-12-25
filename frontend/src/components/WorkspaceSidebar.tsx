import {
  Box,
  BrainCircuit,
  ChevronRight,
  CircleAlert,
  Cpu,
  Info,
  Layers,
  LoaderCircle,
  Orbit,
  Plus,
  RefreshCw,
  Search,
  Waypoints,
  Workflow,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';

import { listModels, toErrorMessage } from '../lib/api';
import { formatCompactNumber, formatInteger, formatShape } from '../lib/format';
import { hubArchitectureInfo } from '../lib/hubArchitecture';
import type { ModelIR, ModelRecord } from '../types/model';

const MODEL_ICONS = [Box, BrainCircuit, Orbit, Layers, Waypoints, Workflow, Cpu];
const MODEL_COLORS = ['#2e98ff', '#8e6bff', '#f5a64c', '#e66ca8', '#2dc39e', '#5295ff'];

export function ModelLibraryPanel({ currentModelId }: { currentModelId: string }) {
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [filter, setFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const response = await listModels();
      setModels(response.items);
      setError(null);
    } catch (caught) {
      setError(toErrorMessage(caught));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    // Model list is external server state.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void load();
  }, [load]);

  const visibleModels = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    if (!needle) return models;
    return models.filter((model) => model.name.toLowerCase().includes(needle));
  }, [filter, models]);

  return (
    <section className="nv-panel model-library-panel" aria-label="模型库">
      <header className="model-library-panel__head">
        <h2>模型库</h2>
        <div className="model-library-panel__actions">
          <button
            type="button"
            className="nv-icon-button"
            aria-label="刷新模型库"
            title="刷新模型库"
            onClick={() => void load()}
          >
            <RefreshCw size={15} className={loading ? 'spin' : undefined} />
          </button>
          <Link to="/library?import=1" className="nv-button nv-button--import">
            <Plus size={15} strokeWidth={2.4} /> 导入模型
          </Link>
        </div>
      </header>

      <div className="model-library-panel__search">
        <Search size={15} aria-hidden="true" />
        <input
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
          placeholder="搜索模型..."
          aria-label="筛选模型"
          spellCheck={false}
        />
      </div>

      <div className="model-library-list">
        {visibleModels.map((model, index) => {
          const Icon = MODEL_ICONS[index % MODEL_ICONS.length];
          const active = model.id === currentModelId;
          return (
            <Link
              key={model.id}
              to={`/models/${model.id}`}
              className={`model-side-row ${active ? 'is-active' : ''}`}
              title={`${model.name} · ${model.format.toUpperCase()}`}
              aria-current={active ? 'page' : undefined}
            >
              <span
                className="model-side-row__icon"
                style={{
                  ['--model-color' as string]: MODEL_COLORS[index % MODEL_COLORS.length],
                }}
              >
                <Icon size={17} />
              </span>
              <span className="model-side-row__name">{model.name}</span>
              <span className="model-side-row__tag">{model.format.toUpperCase()}</span>
              {active && <ChevronRight size={15} className="model-side-row__chevron" />}
            </Link>
          );
        })}

        {visibleModels.length === 0 && !loading && (
          <div className="model-library-empty">
            {error ? (
              <>
                <CircleAlert size={18} />
                <span>模型库暂时不可用</span>
                <button type="button" onClick={() => void load()}>
                  重试
                </button>
              </>
            ) : filter.trim() ? (
              <span>没有匹配的模型</span>
            ) : (
              <span>还没有模型，导入一个 ONNX 文件开始探索。</span>
            )}
          </div>
        )}
        {loading && models.length === 0 && (
          <div className="model-library-empty">
            <LoaderCircle size={16} className="spin" />
            <span>正在读取模型库…</span>
          </div>
        )}
      </div>
    </section>
  );
}

interface ModelInfoPanelProps {
  ir: ModelIR;
  onShowDetails: () => void;
  versions?: ModelRecord[];
  onVersionChange?: (modelId: string) => void;
  artifacts?: ModelRecord['artifacts'];
}

export function ModelInfoPanel({
  ir,
  onShowDetails,
  versions = [],
  onVersionChange,
  artifacts = [],
}: ModelInfoPanelProps) {
  const blockCount = ir.nodes.filter(
    (node) => node.kind === 'module' && node.category === 'block',
  ).length;
  const topModuleCount = ir.nodes.filter(
    (node) => node.kind === 'module' && node.parent_id === null,
  ).length;
  const hubInfo = hubArchitectureInfo(ir);
  const layerCount = hubInfo?.layer_count ?? (blockCount || topModuleCount);
  const inputShape = ir.inputs[0];
  const outputShape = ir.outputs[0];
  const inputShapeText = inputShape
    ? ir.inputs.length > 1
      ? `${ir.inputs.length} 个 · ${formatShape(inputShape.shape)}`
      : formatShape(inputShape.shape)
    : '—';
  const inputShapeTitle = ir.inputs
    .map((tensor) => `${tensor.name}: ${formatShape(tensor.shape)}`)
    .join(' · ');
  const outputShapeText = outputShape
    ? ir.outputs.length > 1
      ? `${ir.outputs.length} 个 · ${formatShape(outputShape.shape)}`
      : formatShape(outputShape.shape)
    : '—';
  const outputShapeTitle = ir.outputs
    .map((tensor) => `${tensor.name}: ${formatShape(tensor.shape)}`)
    .join(' · ');
  const bundleRoles = artifacts
    .filter((artifact) => artifact.role !== 'model')
    .map((artifact) =>
      artifact.role === 'code'
        ? '代码'
        : artifact.role === 'config'
          ? '配置'
          : artifact.role === 'index'
            ? '索引'
            : '权重',
    );

  return (
    <section className="nv-panel model-info-panel" aria-labelledby="model-info-title">
      <header className="nv-panel__head">
        <h2 id="model-info-title">模型信息</h2>
        <Info size={14} aria-hidden="true" />
      </header>
      <dl className="model-info-list">
        <div>
          <dt>版本</dt>
          <dd className="model-info-version">
            {versions.length > 1 && onVersionChange ? (
              <select
                aria-label="切换模型版本"
                value={ir.model_id}
                onChange={(event) => onVersionChange(event.target.value)}
              >
                {versions.map((record) => (
                  <option key={record.id} value={record.id}>
                    {record.version}
                    {record.parse_status === 'parsed' ? '' : ' · 待解析'}
                  </option>
                ))}
              </select>
            ) : (
              ir.version
            )}
          </dd>
        </div>
        <div>
          <dt>框架</dt>
          <dd className="model-info-framework">
            <i />
            {ir.framework.toUpperCase()}
          </dd>
        </div>
        {bundleRoles.length > 0 && (
          <div>
            <dt>文件</dt>
            <dd
              className="model-info-files"
              title={artifacts
                .map((artifact) => `${artifact.role}: ${artifact.filename}`)
                .join('\n')}
            >
              {bundleRoles.join(' · ')}
            </dd>
          </div>
        )}
        <div>
          <dt>{hubInfo ? '参数估算' : '参数量'}</dt>
          <dd title={formatInteger(ir.summary.total_parameters)}>
            {formatCompactNumber(ir.summary.total_parameters)}
          </dd>
        </div>
        <div>
          <dt
            title={
              hubInfo
                ? '来自 config.json 的层数字段（num_hidden_layers 等）'
                : '顶层 category=block 的模块数；与 3D 的执行级 / 深度层不是同一口径'
            }
          >
            {hubInfo ? '模型层数' : 'Block 层数'}
          </dt>
          <dd
            title={
              hubInfo
                ? '来自 config.json 的模型层数字段'
                : '顶层 Transformer Block 数（不是 3D 的拓扑执行级）'
            }
          >
            {layerCount || '—'}
          </dd>
        </div>
        <div>
          <dt>计算量</dt>
          <dd className="model-info-pending" title="尚未执行 FLOPs 估算">
            —
          </dd>
        </div>
        <div>
          <dt>输入形状</dt>
          <dd title={inputShapeTitle || inputShape?.name}>{inputShapeText}</dd>
        </div>
        <div>
          <dt>输出形状</dt>
          <dd title={outputShapeTitle || outputShape?.name}>{outputShapeText}</dd>
        </div>
      </dl>
      <button type="button" className="model-info-details" onClick={onShowDetails}>
        查看详细信息
        <ChevronRight size={15} />
      </button>
    </section>
  );
}
