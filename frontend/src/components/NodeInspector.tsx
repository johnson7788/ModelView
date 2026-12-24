import { FlipHorizontal2, Info, X } from 'lucide-react';
import { useMemo } from 'react';

import { categoryMeta } from '../lib/category';
import { formatCompactNumber, formatInteger, formatShape, formatTensor } from '../lib/format';
import { indexNodes } from '../lib/graph';
import type { ModelIR, ModelNode, ParameterInfo, TensorSpec } from '../types/model';

interface NodeInspectorProps {
  ir: ModelIR;
  node: ModelNode | null;
  expanded: Record<string, boolean>;
  onSelect: (nodeId: string) => void;
  onClose: () => void;
}

function displayAttribute(value: unknown): string {
  if (Array.isArray(value)) return value.map((item) => displayAttribute(item)).join(', ');
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean' || value === null) {
    return String(value);
  }
  return JSON.stringify(value);
}

function TensorRows({ tensors, emptyLabel }: { tensors: TensorSpec[]; emptyLabel: string }) {
  if (tensors.length === 0) {
    return <p className="inspector-empty-line">{emptyLabel}</p>;
  }
  return (
    <div className="tensor-list">
      {tensors.map((tensor, index) => (
        <div className="tensor-row" key={`${tensor.name}-${index}`}>
          <div className="tensor-row__head">
            <span className="tensor-row__index">{String(index + 1).padStart(2, '0')}</span>
            <span className="tensor-row__name" title={tensor.name}>
              {tensor.name}
            </span>
          </div>
          <div className="tensor-row__values">
            <code>{tensor.dtype}</code>
            <code className="tensor-row__shape">{formatShape(tensor.shape)}</code>
            <span className={`tensor-source tensor-source--${tensor.shape_source}`}>
              {tensor.shape_source === 'inferred'
                ? 'INFERRED'
                : tensor.shape_source === 'declared'
                  ? 'DECLARED'
                  : 'UNKNOWN'}
            </span>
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
  if (names.length === 0) return null;
  return (
    <section className="inspector-section">
      <h4 className="inspector-label">WEIGHTS / 权重</h4>
      <div className="weight-list">
        {names.map((name) => {
          const info = parameters.get(name);
          return (
            <div className="weight-row" key={name}>
              <span title={name}>{name}</span>
              <code>{info ? formatShape(info.shape) : '?'}</code>
              {info && <small>{formatCompactNumber(info.count)}</small>}
            </div>
          );
        })}
      </div>
    </section>
  );
}

function NoSelection({ ir, onSelect }: { ir: ModelIR; onSelect: (id: string) => void }) {
  const warnings = ir.metadata.warnings ?? [];
  const modules = ir.nodes.filter((node) => node.kind === 'module');
  return (
    <>
      <div className="inspector-empty">
        <span className="inspector-empty__mark" aria-hidden="true">
          ◌
        </span>
        <span className="eyebrow eyebrow--tight">NODE INSPECTOR</span>
        <h2>选择一个节点。</h2>
        <p>点击画布上的任意节点，查看它的张量签名、参数、算子属性与连接语义。</p>
      </div>

      <section className="inspector-section">
        <h4 className="inspector-label">MODEL SUMMARY</h4>
        <div className="inspector-metrics">
          <div>
            <span>算子</span>
            <strong>{formatInteger(ir.summary.node_count)}</strong>
          </div>
          <div>
            <span>模块</span>
            <strong>{formatInteger(ir.summary.module_count)}</strong>
          </div>
          <div>
            <span>总参数</span>
            <strong title={formatInteger(ir.summary.total_parameters)}>
              {formatCompactNumber(ir.summary.total_parameters)}
            </strong>
          </div>
          <div>
            <span>边</span>
            <strong>{formatInteger(ir.summary.edge_count)}</strong>
          </div>
        </div>
      </section>

      {modules.length > 0 && (
        <section className="inspector-section">
          <h4 className="inspector-label">INFERRED MODULES / 推断模块</h4>
          <div className="inspector-module-list">
            {modules.map((module) => (
              <button
                type="button"
                key={module.id}
                className="inspector-module-chip"
                onClick={() => onSelect(module.id)}
              >
                <i style={{ backgroundColor: categoryMeta(module.category).color }} />
                {module.name}
                <span>{module.children.length}</span>
              </button>
            ))}
          </div>
        </section>
      )}

      <section className="inspector-section">
        <h4 className="inspector-label">HOW TO READ / 阅读方式</h4>
        <ol className="inspector-guide">
          <li>单击节点，在右侧查看输入输出、维度与参数。</li>
          <li>双击模块或点击节点上的箭头展开内部算子。</li>
          <li>在左侧搜索名称，会自动展开所属模块并聚焦。</li>
        </ol>
      </section>

      {warnings.length > 0 && (
        <section className="inspector-section">
          <h4 className="inspector-label">
            <Info size={12} /> PARSER NOTES / {warnings.length}
          </h4>
          <ul className="inspector-warnings">
            {warnings.slice(0, 3).map((warning, index) => (
              <li key={`${warning.code}-${index}`}>
                <code>{warning.code}</code>
                <span>{warning.message}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

export function NodeInspector({ ir, node, expanded, onSelect, onClose }: NodeInspectorProps) {
  const byId = useMemo(() => indexNodes(ir), [ir]);
  const parameters = useMemo(
    () => new Map(ir.parameters.map((parameter) => [parameter.name, parameter])),
    [ir.parameters],
  );

  if (!node) {
    return (
      <aside className="inspector" aria-label="节点检查器">
        <div className="inspector__scroll">
          <NoSelection ir={ir} onSelect={onSelect} />
        </div>
      </aside>
    );
  }

  const meta = categoryMeta(node.category);
  const isModule = node.kind === 'module';
  const activationInputs = node.inputs.filter((tensor) => tensor.role !== 'parameter');
  const parameterNames = node.parameters?.weight_names ?? [];
  const children = node.children.map((id) => byId.get(id)).filter(Boolean) as ModelNode[];
  const parent = node.parent_id ? byId.get(node.parent_id) : undefined;
  const attributes = Object.entries(node.attributes);
  const evidence = typeof node.metadata.evidence === 'string' ? node.metadata.evidence : undefined;
  const inputText = activationInputs.map((tensor) => tensor.name).join(', ');

  return (
    <aside className="inspector" aria-label="节点检查器">
      <div className="inspector__scroll">
        <header className="inspector-head">
          <div className="eyebrow eyebrow--tight">
            <span className="eyebrow__index">
              {isModule ? 'MOD' : node.kind === 'io' ? 'I/O' : 'OP'}
            </span>
            NODE INSPECTOR
          </div>
          <button
            type="button"
            className="icon-button icon-button--subtle"
            onClick={onClose}
            aria-label="关闭节点检查器"
            title="取消选择"
          >
            <X size={16} />
          </button>
        </header>

        <div className="inspector-title" style={{ ['--node-color' as string]: meta.color }}>
          <span className="inspector-title__rule" />
          <span className="inspector-title__type">
            {node.op_type} <span>· {meta.label}</span>
          </span>
          <h2 title={node.name}>{node.name}</h2>
          <p className="inspector-id">
            ID <code>{node.id}</code>
          </p>
          {parent && (
            <button type="button" className="inspector-parent" onClick={() => onSelect(parent.id)}>
              <FlipHorizontal2 size={12} /> {parent.name} 的内部节点
            </button>
          )}
        </div>

        {isModule && (
          <div className="inspector-note">
            <span className="inspector-note__tag">STRUCTURAL INFERENCE</span>
            <p>
              这是一个根据子图结构推断的语义模块，不是 ONNX 原生节点。
              {evidence && <> 识别依据：{evidence}。</>}
            </p>
            {expanded[node.id] ? (
              <p className="inspector-note__state">
                当前已展开：可在左侧模块树中收起，或使用画布工具栏“折叠”。
              </p>
            ) : (
              <p className="inspector-note__state">双击节点或点击其右上角箭头，可展开内部算子。</p>
            )}
          </div>
        )}

        {isModule && children.length > 0 && (
          <section className="inspector-section">
            <h4 className="inspector-label">CHILDREN / 内部节点</h4>
            <div className="inspector-children">
              {children.map((child) => (
                <button
                  type="button"
                  key={child.id}
                  className="inspector-child"
                  onClick={() => onSelect(child.id)}
                >
                  <span>{child.name}</span>
                  <small>{child.op_type}</small>
                </button>
              ))}
            </div>
          </section>
        )}

        <section className="inspector-section">
          <h4 className="inspector-label">TENSOR SIGNATURE</h4>
          <div className="inspector-subheading">
            <span>INPUTS</span>
            <span>{activationInputs.length}</span>
          </div>
          <TensorRows tensors={activationInputs} emptyLabel="无数据输入" />
          <div className="inspector-subheading">
            <span>OUTPUTS</span>
            <span>{node.outputs.length}</span>
          </div>
          <TensorRows tensors={node.outputs} emptyLabel="无输出" />
        </section>

        {node.parameters && node.parameters.total > 0 && (
          <section className="inspector-section">
            <h4 className="inspector-label">PARAMETERS / 参数量</h4>
            <div className="inspector-parameter-total">
              <strong>{formatInteger(node.parameters.total)}</strong>
              <span>
                weights in this {isModule ? 'module' : 'operator'}
                <small>TRAINABLE · ONNX 未声明</small>
              </span>
            </div>
          </section>
        )}

        <WeightRows names={parameterNames} parameters={parameters} />

        {attributes.length > 0 && (
          <section className="inspector-section">
            <h4 className="inspector-label">OPERATOR ATTRIBUTES</h4>
            <dl className="attribute-list">
              {attributes.map(([name, value]) => (
                <div className="attribute-row" key={name}>
                  <dt>{name}</dt>
                  <dd>
                    <code>{displayAttribute(value)}</code>
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        )}

        <section className="inspector-section inspector-section--connection">
          <h4 className="inspector-label">CONNECTION CONTEXT</h4>
          <p className="inspector-connection">
            {activationInputs.length === 0
              ? '图边界节点，无上游算子。'
              : `接收 ${activationInputs.length} 个上游张量：${inputText}。`}
          </p>
          {node.outputs.length > 0 && (
            <p className="inspector-connection">
              输出张量 <code>{formatTensor(node.outputs[0])}</code>
            </p>
          )}
        </section>
      </div>
    </aside>
  );
}
