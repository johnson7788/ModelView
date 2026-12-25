import { ChevronDown, ChevronRight, Search, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties } from 'react';

import { categoryMeta } from '../lib/category';
import { formatCompactNumber } from '../lib/format';
import { indexNodes, searchModelNodes } from '../lib/graph';
import { orderedChildren, orderedTopLevelNodes } from '../lib/modelInsight';
import type { ModelIR, ModelNode } from '../types/model';

interface ModelOutlineProps {
  ir: ModelIR;
  initialQuery?: string;
  selectedNodeId: string | null;
  expanded: Record<string, boolean>;
  onFocusNode: (nodeId: string) => void;
  onToggleModule: (moduleId: string) => void;
}

interface OutlineNodeProps {
  ir: ModelIR;
  node: ModelNode;
  depth: number;
  byId: Map<string, ModelNode>;
  selectedNodeId: string | null;
  expanded: Record<string, boolean>;
  onFocusNode: (nodeId: string) => void;
  onToggleModule: (moduleId: string) => void;
}

function OutlineNode({
  ir,
  node,
  depth,
  byId,
  selectedNodeId,
  expanded,
  onFocusNode,
  onToggleModule,
}: OutlineNodeProps) {
  const isModule = node.kind === 'module';
  const isExpanded = expanded[node.id] === true;
  const children = isModule
    ? [...orderedChildren(ir, node)].sort(
        (left, right) => Number(right.kind === 'module') - Number(left.kind === 'module'),
      )
    : [];
  const selected = selectedNodeId === node.id;
  const meta = categoryMeta(node.category);
  const style = {
    ['--depth' as string]: depth,
    ['--node-color' as string]: meta.color,
  } as CSSProperties;

  return (
    <li
      className={`outline-node ${selected ? 'is-selected' : ''}`}
      role="treeitem"
      aria-expanded={isModule ? isExpanded : undefined}
    >
      <div className="outline-tree-row" style={style}>
        {isModule ? (
          <button
            type="button"
            className="outline-chevron"
            onClick={() => onToggleModule(node.id)}
            aria-expanded={isExpanded}
            aria-label={`${isExpanded ? '折叠' : '展开'} ${node.name}`}
          >
            {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          </button>
        ) : (
          <span className="outline-bullet" aria-hidden="true" />
        )}
        <button
          type="button"
          className={`outline-row__main ${isModule ? 'outline-row__main--module' : ''} ${
            selected ? 'is-selected' : ''
          }`}
          onClick={() => onFocusNode(node.id)}
          title={`${node.name} · ${node.op_type}`}
        >
          <span className="outline-row__name">{node.name}</span>
          {isModule && <span className="outline-row__count">({node.children.length})</span>}
          {node.kind === 'io' && (
            <span className="outline-row__kind">{node.io_role === 'input' ? '输入' : '输出'}</span>
          )}
        </button>
      </div>
      {isModule && isExpanded && children.length > 0 && (
        <ul className="outline-children" role="group">
          {children.map((child) => (
            <OutlineNode
              key={child.id}
              ir={ir}
              node={child}
              depth={depth + 1}
              byId={byId}
              selectedNodeId={selectedNodeId}
              expanded={expanded}
              onFocusNode={onFocusNode}
              onToggleModule={onToggleModule}
            />
          ))}
        </ul>
      )}
    </li>
  );
}

export function ModelOutline({
  ir,
  initialQuery = '',
  selectedNodeId,
  expanded,
  onFocusNode,
  onToggleModule,
}: ModelOutlineProps) {
  const [query, setQuery] = useState(initialQuery);
  const searchRef = useRef<HTMLInputElement>(null);
  const byId = useMemo(() => indexNodes(ir), [ir]);
  const matches = useMemo(() => searchModelNodes(ir, query), [ir, query]);
  const topLevel = useMemo(() => orderedTopLevelNodes(ir), [ir]);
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
    <div className="outline" aria-label="模型结构导航">
      <div className="outline__header">
        <div className="outline__heading-row">
          <h3>模型结构树</h3>
          <span className="outline__summary" title="算子 · 模块 · 参数">
            {ir.summary.node_count} ops · {ir.summary.module_count} mods ·{' '}
            {formatCompactNumber(ir.summary.total_parameters)}
          </span>
        </div>
        <div className="outline-search">
          <Search size={14} aria-hidden="true" />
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
          <ul className="outline-tree" role="tree" aria-label="模型结构树">
            <li className="outline-root">
              <span className="outline-root__dot" aria-hidden="true" />
              <span className="outline-root__name">{ir.name}</span>
              <span className="outline-root__meta">{ir.framework.toUpperCase()}</span>
            </li>
            {topLevel.map((node) => (
              <OutlineNode
                key={node.id}
                ir={ir}
                node={node}
                depth={1}
                byId={byId}
                selectedNodeId={selectedNodeId}
                expanded={expanded}
                onFocusNode={onFocusNode}
                onToggleModule={onToggleModule}
              />
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
