import { ChevronDown, ChevronRight, Search, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';

import { categoryMeta } from '../lib/category';
import { formatCompactNumber } from '../lib/format';
import { indexNodes, searchModelNodes } from '../lib/graph';
import type { ModelIR, ModelNode } from '../types/model';

interface ModelOutlineProps {
  ir: ModelIR;
  selectedNodeId: string | null;
  expanded: Record<string, boolean>;
  onFocusNode: (nodeId: string) => void;
  onToggleModule: (moduleId: string) => void;
}

function NodeRows({
  nodes,
  selectedNodeId,
  onFocusNode,
  nested = false,
}: {
  nodes: ModelNode[];
  selectedNodeId: string | null;
  onFocusNode: (nodeId: string) => void;
  nested?: boolean;
}) {
  return (
    <>
      {nodes.map((node) => {
        const meta = categoryMeta(node.category);
        return (
          <button
            type="button"
            key={node.id}
            className={`outline-row__main ${nested ? 'outline-row__main--nested' : ''} ${
              selectedNodeId === node.id ? 'is-selected' : ''
            }`}
            onClick={() => onFocusNode(node.id)}
            title={node.name}
          >
            <i style={{ backgroundColor: meta.color }} />
            <span className="outline-row__name">{node.name}</span>
            <span className="outline-row__type">{node.op_type}</span>
          </button>
        );
      })}
    </>
  );
}

function OutlineModule({
  module,
  byId,
  selectedNodeId,
  expanded,
  onFocusNode,
  onToggleModule,
}: {
  module: ModelNode;
  byId: Map<string, ModelNode>;
  selectedNodeId: string | null;
  expanded: Record<string, boolean>;
  onFocusNode: (nodeId: string) => void;
  onToggleModule: (moduleId: string) => void;
}) {
  const isExpanded = expanded[module.id] === true;
  const children = module.children.map((id) => byId.get(id)).filter(Boolean) as ModelNode[];
  return (
    <div className="outline-tree__group">
      <div className="outline-tree__row">
        <button
          type="button"
          className="outline-chevron"
          onClick={() => onToggleModule(module.id)}
          aria-expanded={isExpanded}
          aria-label={`${isExpanded ? '折叠' : '展开'} ${module.name}`}
        >
          {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>
        <button
          type="button"
          className={`outline-row__main outline-row__main--module ${
            selectedNodeId === module.id ? 'is-selected' : ''
          }`}
          onClick={() => onFocusNode(module.id)}
          title={`${module.name} · ${module.children.length} 个内部节点`}
        >
          <i style={{ backgroundColor: categoryMeta(module.category).color }} />
          <span className="outline-row__name">{module.name}</span>
          <span className="outline-row__count">{module.children.length}</span>
        </button>
      </div>
      {isExpanded && children.length > 0 && (
        <div className="outline-children">
          {children.map((child) =>
            child.kind === 'module' ? (
              <OutlineModule
                key={child.id}
                module={child}
                byId={byId}
                selectedNodeId={selectedNodeId}
                expanded={expanded}
                onFocusNode={onFocusNode}
                onToggleModule={onToggleModule}
              />
            ) : (
              <button
                type="button"
                key={child.id}
                className={`outline-row__main outline-row__main--nested ${
                  selectedNodeId === child.id ? 'is-selected' : ''
                }`}
                onClick={() => onFocusNode(child.id)}
                title={child.name}
              >
                <i style={{ backgroundColor: categoryMeta(child.category).color }} />
                <span className="outline-row__name">{child.name}</span>
                <span className="outline-row__type">{child.op_type}</span>
              </button>
            ),
          )}
        </div>
      )}
    </div>
  );
}

export function ModelOutline({
  ir,
  selectedNodeId,
  expanded,
  onFocusNode,
  onToggleModule,
}: ModelOutlineProps) {
  const [query, setQuery] = useState('');
  const searchRef = useRef<HTMLInputElement>(null);
  const byId = useMemo(() => indexNodes(ir), [ir]);
  const matches = useMemo(() => searchModelNodes(ir, query), [ir, query]);
  const modules = useMemo(
    () => ir.nodes.filter((node) => node.kind === 'module' && node.parent_id === null),
    [ir],
  );
  const boundaryNodes = useMemo(() => ir.nodes.filter((node) => node.kind === 'io'), [ir]);
  const topLevelOps = useMemo(
    () => ir.nodes.filter((node) => node.kind === 'op' && node.parent_id === null),
    [ir],
  );
  const trimmedQuery = query.trim();

  useEffect(() => {
    function handleShortcut(event: KeyboardEvent) {
      if (event.key !== '/' || event.defaultPrevented) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, [contenteditable="true"]')) return;
      event.preventDefault();
      searchRef.current?.focus();
    }
    window.addEventListener('keydown', handleShortcut);
    return () => window.removeEventListener('keydown', handleShortcut);
  }, []);

  return (
    <aside className="outline" aria-label="模型结构导航">
      <div className="outline__header">
        <div className="eyebrow eyebrow--tight">
          <span className="eyebrow__index">03</span>
          STRUCTURE INDEX
        </div>
        <div className="outline__heading-row">
          <h2>结构导航</h2>
          <span className="outline__model-version">{ir.version}</span>
        </div>
        <p className="outline__summary">
          {ir.summary.node_count} 算子 · {ir.summary.module_count} 模块 ·{' '}
          {formatCompactNumber(ir.summary.total_parameters)} 参数
        </p>
      </div>

      <div className="outline-search">
        <Search size={15} aria-hidden="true" />
        <input
          ref={searchRef}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="搜索节点、算子…"
          aria-label="搜索模型节点"
          spellCheck={false}
        />
        {query ? (
          <button
            type="button"
            className="outline-search__clear"
            onClick={() => setQuery('')}
            aria-label="清空搜索"
          >
            <X size={13} />
          </button>
        ) : (
          <kbd>/</kbd>
        )}
      </div>

      <div className="outline__body">
        {trimmedQuery ? (
          <section className="outline-section" aria-label="搜索结果">
            <div className="outline-label">
              <span>SEARCH RESULTS</span>
              <span>{matches.length}</span>
            </div>
            {matches.length === 0 ? (
              <div className="outline-no-result">
                <span>没有匹配的节点</span>
                <small>试试 Softmax、Linear 或 Attention</small>
              </div>
            ) : (
              <div className="outline-results">
                {matches.slice(0, 30).map((node) => {
                  const meta = categoryMeta(node.category);
                  const parent = node.parent_id ? byId.get(node.parent_id) : undefined;
                  return (
                    <button
                      type="button"
                      key={node.id}
                      className={`outline-result ${
                        selectedNodeId === node.id ? 'is-selected' : ''
                      }`}
                      onClick={() => onFocusNode(node.id)}
                    >
                      <span className="outline-result__top">
                        <i style={{ backgroundColor: meta.color }} />
                        <strong>{node.name}</strong>
                        <small>{node.op_type}</small>
                      </span>
                      <span className="outline-result__path">
                        {parent ? `${parent.name} /` : 'TOP LEVEL /'} {meta.label}
                      </span>
                    </button>
                  );
                })}
                {matches.length > 30 && (
                  <p className="outline-results__more">
                    还有 {matches.length - 30} 个结果，请细化搜索。
                  </p>
                )}
                <p className="outline-results__hint">选择结果会自动展开所属模块并聚焦节点。</p>
              </div>
            )}
          </section>
        ) : (
          <>
            <section className="outline-section">
              <div className="outline-label">
                <span>TOP MODULES / 顶层模块</span>
                <span>{modules.length}</span>
              </div>
              <div className="outline-tree">
                {modules.map((module) => (
                  <OutlineModule
                    key={module.id}
                    module={module}
                    byId={byId}
                    selectedNodeId={selectedNodeId}
                    expanded={expanded}
                    onFocusNode={onFocusNode}
                    onToggleModule={onToggleModule}
                  />
                ))}
                {modules.length === 0 && (
                  <p className="outline-empty-note">没有识别到模块，模型以算子图展示。</p>
                )}
              </div>
            </section>

            <section className="outline-section">
              <div className="outline-label">
                <span>BOUNDARY / 边界</span>
                <span>{boundaryNodes.length}</span>
              </div>
              <NodeRows
                nodes={boundaryNodes}
                selectedNodeId={selectedNodeId}
                onFocusNode={onFocusNode}
              />
            </section>

            <section className="outline-section">
              <div className="outline-label">
                <span>DIRECT OPERATORS / 顶层算子</span>
                <span>{topLevelOps.length}</span>
              </div>
              <NodeRows
                nodes={topLevelOps}
                selectedNodeId={selectedNodeId}
                onFocusNode={onFocusNode}
              />
            </section>
          </>
        )}
      </div>

      <div className="outline__footer">
        <span className="status-dot status-dot--teal" /> PARSER {ir.metadata.parser ?? 'onnx'}
        {ir.metadata.opset !== null && ir.metadata.opset !== undefined && (
          <span>· OPSET {String(ir.metadata.opset)}</span>
        )}
      </div>
    </aside>
  );
}
