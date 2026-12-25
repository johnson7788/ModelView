import { ArrowRight, Box, ChevronRight, Info, X } from 'lucide-react';
import { useMemo, useState, type CSSProperties } from 'react';

import { getModelSource, toErrorMessage } from '../lib/api';
import { categoryMeta } from '../lib/category';
import { formatCompactNumber, formatInteger, formatShape, formatTensor } from '../lib/format';
import { indexNodes } from '../lib/graph';
import { findModuleExplanation } from '../lib/moduleExplanations';
import type { ModelIR, ModelNode, ParameterInfo, SourceFile, TensorSpec } from '../types/model';

interface NodeInspectorProps {
  ir: ModelIR;
  node: ModelNode | null;
  onSelect: (nodeId: string) => void;
  onClose: () => void;
}

type DetailTab = 'overview' | 'params' | 'source' | 'viz';

const TABS: Array<{ id: DetailTab; label: string }> = [
  { id: 'overview', label: '概览' },
  { id: 'params', label: '参数' },
  { id: 'source', label: '源码' },
  { id: 'viz', label: '可视化' },
];

const HEATMAP: number[][] = [
  [0.08, 0.15, 0.36, 0.13, 0.19, 0.24],
  [0.06, 0.16, 0.11, 0.17, 0.72, 0.17],
  [0.19, 0.12, 0.21, 0.63, 0.15, 0.29],
  [0.09, 0.17, 0.1, 0.21, 0.25, 0.15],
  [0.11, 0.29, 0.14, 0.12, 0.18, 0.1],
  [0.2, 0.15, 0.74, 0.18, 0.26, 0.12],
];

function displayAttribute(value: unknown): string {
  if (Array.isArray(value)) return value.map((item) => displayAttribute(item)).join(', ');
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean' || value === null) {
    return String(value);
  }
  return JSON.stringify(value);
}

function ModuleGlyph() {
  return (
    <svg viewBox="0 0 64 64" className="detail-module-glyph" aria-hidden="true">
      <defs>
        <linearGradient id="detail-cube" x1="15" y1="15" x2="52" y2="50">
          <stop stopColor="#7fe8ff" />
          <stop offset="0.5" stopColor="#368eff" />
          <stop offset="1" stopColor="#2252c7" />
        </linearGradient>
      </defs>
      <path
        d="M32 6 55 19v26L32 58 9 45V19L32 6Z"
        fill="rgba(40,125,255,.15)"
        stroke="url(#detail-cube)"
        strokeWidth="2"
      />
      <path
        d="M32 7v25m0 0 23 13M32 32 9 19m23 26v13"
        stroke="#62cbff"
        strokeWidth="1.6"
        strokeOpacity="0.85"
      />
      <path
        d="M22 23.5 32 18l10 5.5v13L32 42l-10-5.5v-13Z"
        fill="rgba(64,163,255,.25)"
        stroke="#7ad8ff"
        strokeWidth="1.4"
      />
      <path
        d="M22 23.5 32 29l10-5.5M32 29v13"
        stroke="#8de5ff"
        strokeWidth="1.2"
        strokeOpacity="0.75"
      />
    </svg>
  );
}

function HeatmapPreview() {
  return (
    <div className="detail-heatmap-row">
      <div className="detail-heatmap" role="img" aria-label="注意力权重示例热力图，非真实权重">
        {HEATMAP.map((row, rowIndex) =>
          row.map((value, columnIndex) => (
            <span
              key={`${rowIndex}-${columnIndex}`}
              style={
                {
                  backgroundColor: `rgba(52, 154, 255, ${(0.13 + value * 0.8).toFixed(3)})`,
                } as CSSProperties
              }
            />
          )),
        )}
      </div>
      <div className="detail-heatmap-scale" aria-hidden="true">
        <span>1.0</span>
        <i />
        <span>0.5</span>
        <span>0.0</span>
      </div>
    </div>
  );
}

function TensorRows({ tensors, emptyLabel }: { tensors: TensorSpec[]; emptyLabel: string }) {
  if (tensors.length === 0) return <p className="detail-empty-line">{emptyLabel}</p>;
  return (
    <div className="detail-tensor-list">
      {tensors.map((tensor, index) => (
        <div className="detail-tensor-row" key={`${tensor.name}-${index}`}>
          <div className="detail-tensor-row__head">
            <span>{String(index + 1).padStart(2, '0')}</span>
            <strong title={tensor.name}>{tensor.name}</strong>
          </div>
          <div className="detail-tensor-row__values">
            <code>{tensor.dtype}</code>
            <code className="detail-tensor-row__shape">{formatShape(tensor.shape)}</code>
            <small>{tensor.shape_source.toUpperCase()}</small>
          </div>
        </div>
      ))}
    </div>
  );
}

function WeightRows({
  names,
  parameters,
}: {
  names: string[];
  parameters: Map<string, ParameterInfo>;
}) {
  if (names.length === 0) {
    return <p className="detail-empty-line">这个节点不直接持有权重。</p>;
  }
  return (
    <div className="detail-weight-list">
      {names.map((name) => {
        const info = parameters.get(name);
        return (
          <div className="detail-weight-row" key={name}>
            <span title={name}>{name}</span>
            <code>{info ? formatShape(info.shape) : '?'}</code>
            {info && <small>{formatCompactNumber(info.count)}</small>}
          </div>
        );
      })}
    </div>
  );
}

export function NodeInspector({ ir, node, onSelect, onClose }: NodeInspectorProps) {
  const [tab, setTab] = useState<DetailTab>('overview');
  const [sourceFiles, setSourceFiles] = useState<SourceFile[] | null>(null);
  const [sourceLoading, setSourceLoading] = useState(false);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const byId = useMemo(() => indexNodes(ir), [ir]);
  const parameters = useMemo(
    () => new Map(ir.parameters.map((parameter) => [parameter.name, parameter])),
    [ir.parameters],
  );

  if (!node) {
    return (
      <aside className="nv-panel detail-panel" aria-label="模块详情">
        <header className="detail-panel__head">
          <h2>模块详情</h2>
        </header>
        <div className="detail-empty">
          <span className="detail-empty__icon" aria-hidden="true">
            <Box size={28} />
          </span>
          <h3>选择一个模块。</h3>
          <p>从左侧结构树或 2D 结构图中点击节点，查看输入输出形状、参数和算子属性。</p>
        </div>
      </aside>
    );
  }

  const meta = categoryMeta(node.category);
  const isModule = node.kind === 'module';
  const parent = node.parent_id ? byId.get(node.parent_id) : undefined;
  const activationInputs = node.inputs.filter((tensor) => tensor.role !== 'parameter');
  const boundaryInput =
    activationInputs[0] ??
    (node.kind === 'io' && node.io_role === 'input' ? node.outputs[0] : undefined);
  const boundaryOutput =
    node.outputs[0] ??
    (node.kind === 'io' && node.io_role === 'output' ? node.inputs[0] : undefined);
  const modelOutputShape = ir.outputs[0]?.shape ?? null;
  const outputShapeDiffers =
    Boolean(boundaryOutput) &&
    modelOutputShape !== null &&
    JSON.stringify(boundaryOutput?.shape ?? null) !== JSON.stringify(modelOutputShape);
  const parameterNames = node.parameters?.weight_names ?? [];
  const children = node.children
    .map((id) => byId.get(id))
    .filter((child): child is ModelNode => Boolean(child));
  const attributes = Object.entries(node.attributes);
  const parameterTotal = node.parameters?.total ?? 0;
  const explanation = findModuleExplanation(node.op_type);
  const evidence = typeof node.metadata.evidence === 'string' ? node.metadata.evidence : null;
  const nodeSource =
    node.source && typeof node.source === 'object'
      ? (node.source as { file?: unknown; line?: unknown; symbol?: unknown })
      : null;
  const sourceFile = nodeSource
    ? (sourceFiles?.find((file) => file.path === nodeSource.file) ?? sourceFiles?.[0])
    : undefined;
  const sourceLine =
    typeof nodeSource?.line === 'number' && Number.isFinite(nodeSource.line)
      ? nodeSource.line
      : null;

  async function loadSource() {
    if (sourceLoading || sourceFiles !== null) return;
    setSourceLoading(true);
    setSourceError(null);
    try {
      setSourceFiles((await getModelSource(ir.model_id)).files);
    } catch (error) {
      setSourceError(toErrorMessage(error));
    } finally {
      setSourceLoading(false);
    }
  }

  function selectTab(nextTab: DetailTab) {
    setTab(nextTab);
    if (nextTab === 'source' && ir.framework === 'pytorch') void loadSource();
  }

  return (
    <aside
      className="nv-panel detail-panel"
      aria-label="模块详情"
      style={{ ['--detail-color' as string]: meta.color } as CSSProperties}
    >
      <header className="detail-panel__head">
        <h2>模块详情</h2>
        <button
          type="button"
          className="detail-panel__close"
          onClick={onClose}
          aria-label="关闭模块详情"
          title="取消选择"
        >
          <X size={17} />
        </button>
      </header>

      <div className="detail-panel__scroll">
        <div className="detail-identity">
          <ModuleGlyph />
          <div className="detail-identity__copy">
            <h3 title={node.name}>{node.name}</h3>
            <div className="detail-identity__tags">
              {parent ? (
                <button type="button" onClick={() => onSelect(parent.id)}>
                  {parent.name}
                </button>
              ) : (
                <span>{isModule ? '结构模块' : '算子节点'}</span>
              )}
              {isModule && node.metadata.inferred === true && <em>INFERRED</em>}
            </div>
          </div>
        </div>

        <div className="detail-tabs" role="tablist" aria-label="模块详情页签">
          {TABS.map((item) => (
            <button
              type="button"
              key={item.id}
              role="tab"
              aria-selected={tab === item.id}
              className={tab === item.id ? 'is-active' : ''}
              onClick={() => selectTab(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        {tab === 'overview' && (
          <div className="detail-tab-body">
            <dl className="detail-fields">
              <div>
                <dt>输入形状</dt>
                <dd title={boundaryInput?.name}>{formatShape(boundaryInput?.shape ?? null)}</dd>
              </div>
              <div>
                <dt>输出形状</dt>
                <dd title={boundaryOutput?.name}>{formatShape(boundaryOutput?.shape ?? null)}</dd>
              </div>
              <div>
                <dt>参数量</dt>
                <dd title={parameterTotal ? formatInteger(parameterTotal) : '不直接持有参数'}>
                  {parameterTotal ? formatCompactNumber(parameterTotal) : '—'}
                </dd>
              </div>
              <div>
                <dt>计算量</dt>
                <dd className="detail-pending" title="尚未进行 FLOPs 估算">
                  —
                </dd>
              </div>
            </dl>

            {outputShapeDiffers && modelOutputShape && (
              <p className="detail-shape-context" data-shape-context="true">
                <Info size={12} />
                这里是当前节点自身的输出张量；模型最终输出为{' '}
                <code>{formatShape(modelOutputShape)}</code>
              </p>
            )}

            <section
              className={`detail-explanation${explanation ? '' : ' is-empty'}`}
              aria-label="节点解释"
              data-explanation-match={explanation ? 'true' : 'false'}
            >
              <div className="detail-section-title">
                <h4>节点解释</h4>
                <span>{explanation ? 'COMMON OP NOTE' : 'NOT COVERED'}</span>
              </div>
              {explanation ? (
                <>
                  <strong className="detail-explanation__label">{explanation.label}</strong>
                  <p className="detail-explanation__summary">{explanation.summary}</p>
                  <div className="detail-explanation__block">
                    <b>作用</b>
                    <p>{explanation.role}</p>
                  </div>
                  {explanation.cues && explanation.cues.length > 0 && (
                    <div className="detail-explanation__block">
                      <b>看图提示</b>
                      <ul>
                        {explanation.cues.map((cue) => (
                          <li key={cue}>{cue}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {explanation.related && explanation.related.length > 0 && (
                    <p className="detail-explanation__related">
                      相关算子：{explanation.related.join(' · ')}
                    </p>
                  )}
                </>
              ) : (
                <p className="detail-explanation__summary">
                  解释词典暂未收录 <code>{node.op_type}</code>。可在
                  <code>moduleExplanations.json</code> 里补充一条后刷新页面。
                </p>
              )}
            </section>

            <div className="detail-divider" />

            <section>
              <div className="detail-section-title">
                <h4>注意力权重（示例）</h4>
                <span title="结构演示数据，不是模型实际计算结果">示例</span>
              </div>
              <HeatmapPreview />
            </section>

            <button type="button" className="detail-more" onClick={() => setTab('params')}>
              <span>
                <Box size={14} /> 查看详情
              </span>
              <ArrowRight size={15} />
            </button>

            {isModule && evidence && (
              <p className="detail-evidence">
                <Info size={13} />
                {evidence}
              </p>
            )}
          </div>
        )}

        {tab === 'params' && (
          <div className="detail-tab-body">
            <dl className="detail-fields detail-fields--compact">
              <div>
                <dt>直接参数</dt>
                <dd>{parameterTotal ? formatInteger(parameterTotal) : '—'}</dd>
              </div>
              <div>
                <dt>权重张量</dt>
                <dd>{parameterNames.length || '—'}</dd>
              </div>
              <div>
                <dt>可训练参数</dt>
                <dd>{node.parameters?.trainable === null ? 'ONNX 未声明' : '—'}</dd>
              </div>
            </dl>

            <section className="detail-subsection">
              <h4>权重</h4>
              <WeightRows names={parameterNames} parameters={parameters} />
            </section>

            {isModule && children.length > 0 && (
              <section className="detail-subsection">
                <h4>内部节点 · {children.length}</h4>
                <div className="detail-children">
                  {children.map((child) => (
                    <button type="button" key={child.id} onClick={() => onSelect(child.id)}>
                      <span>{child.name}</span>
                      <small>{child.op_type}</small>
                      <ChevronRight size={13} />
                    </button>
                  ))}
                </div>
              </section>
            )}

            {attributes.length > 0 && (
              <section className="detail-subsection">
                <h4>算子属性</h4>
                <dl className="detail-attributes">
                  {attributes.map(([name, value]) => (
                    <div key={name}>
                      <dt>{name}</dt>
                      <dd>
                        <code>{displayAttribute(value)}</code>
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}
          </div>
        )}

        {tab === 'source' && (
          <div className="detail-tab-body">
            {ir.framework === 'pytorch' ? (
              sourceLoading && !sourceFile ? (
                <div className="detail-placeholder" role="status">
                  <strong>正在读取 model.py…</strong>
                  <p>源码只在查看时读取，不参与结构解析。</p>
                </div>
              ) : sourceError ? (
                <div className="detail-placeholder" role="alert">
                  <strong>源码读取失败</strong>
                  <p>{sourceError}</p>
                </div>
              ) : sourceFile ? (
                <>
                  <div className="detail-source-meta">
                    <div>
                      <strong>{sourceFile.path}</strong>
                      <span>
                        {typeof nodeSource?.symbol === 'string' ? nodeSource.symbol : node.op_type}
                        {sourceLine ? ` · 第 ${sourceLine} 行` : ' · 类定义'}
                      </span>
                    </div>
                    {typeof node.metadata.pytorch_module_path === 'string' && (
                      <code>{node.metadata.pytorch_module_path}</code>
                    )}
                  </div>
                  <div className="detail-source-code" role="region" aria-label="模型源码">
                    {sourceFile.content.split('\n').map((line, index) => (
                      <div
                        key={index}
                        className={`detail-source-line ${index + 1 === sourceLine ? 'is-highlight' : ''}`}
                        aria-current={index + 1 === sourceLine ? 'true' : undefined}
                      >
                        <span className="detail-source-line__no">{index + 1}</span>
                        <code>{line || ' '}</code>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="detail-placeholder">
                  <strong>这个节点没有源码位置</strong>
                  <p>FX placeholder / output 是计算图边界，不是用户模型代码中的一次算子调用。</p>
                  <code>node.id = {node.id}</code>
                </div>
              )
            ) : (
              <div className="detail-placeholder">
                <strong>暂无源码映射</strong>
                <p>
                  ONNX 文件没有 Python 源码位置。ONNX 模型保留节点 ID 与算子属性；PyTorch
                  模型可在这里查看对应 forward 调用行。
                </p>
                <code>node.id = {node.id}</code>
                <code>node.op_type = {node.op_type}</code>
              </div>
            )}
          </div>
        )}

        {tab === 'viz' && (
          <div className="detail-tab-body">
            <section className="detail-subsection">
              <h4>输入张量 · {activationInputs.length}</h4>
              <TensorRows tensors={activationInputs} emptyLabel="无数据输入" />
            </section>
            <section className="detail-subsection">
              <h4>输出张量 · {node.outputs.length}</h4>
              <TensorRows tensors={node.outputs} emptyLabel="无输出" />
            </section>
            {node.outputs[0] && (
              <p className="detail-output-hint">
                主输出 <code>{formatTensor(node.outputs[0])}</code>
              </p>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
