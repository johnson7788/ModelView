import { ChevronDown } from 'lucide-react';
import { Handle, Position, type NodeProps } from '@xyflow/react';
import type { CSSProperties, ReactNode } from 'react';

import { categoryMeta } from '../lib/category';
import { formatCompactNumber, formatShape } from '../lib/format';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelFlowNode } from '../visualization/layouts/dagreLayout';

export function ModelNodeView({ data, selected }: NodeProps<ModelFlowNode>) {
  const { node } = data;
  const toggleModule = useWorkspaceStore((state) => state.toggleModule);
  const meta = categoryMeta(node.category);
  const isModule = node.kind === 'module';
  const isInput = node.kind === 'io' && node.io_role === 'input';
  const isOutput = node.kind === 'io' && node.io_role === 'output';
  const colorStyle = { '--node-color': meta.color } as CSSProperties;
  const firstOutput = node.outputs[0];
  const weightCount = node.parameters?.total ?? 0;
  const diffStatus = data.diff ?? 'unchanged';
  const diffLabel = {
    unchanged: '',
    added: '＋ 新增',
    removed: '− 删除',
    modified: '✎ 修改',
    uncertain: '？未确定',
  }[diffStatus];

  let footer: ReactNode;
  if (isModule) {
    footer = (
      <>
        <span>{node.children.length} 个内部节点</span>
        <span className="mv-node__hint">双击展开</span>
      </>
    );
  } else if (node.kind === 'io') {
    footer = (
      <>
        <span>{isInput ? '模型输入' : '模型输出'}</span>
        <span className="mv-node__shape">
          {formatShape(firstOutput?.shape ?? node.inputs[0]?.shape ?? null)}
        </span>
      </>
    );
  } else {
    footer = (
      <>
        <span className="mv-node__shape">
          {firstOutput ? formatShape(firstOutput.shape) : '无输出'}
        </span>
        {weightCount > 0 && (
          <span className="mv-node__weights">{formatCompactNumber(weightCount)} 参数</span>
        )}
      </>
    );
  }

  return (
    <div
      className={`mv-node mv-node--${node.kind} ${selected ? 'is-selected' : ''} ${
        isModule ? 'mv-node--module' : ''
      } ${diffStatus === 'unchanged' ? '' : `is-diff-${diffStatus}`}`}
      style={colorStyle}
      title={node.name}
      data-node-id={node.id}
      data-category={node.category}
      data-diff-status={diffStatus}
    >
      {!isInput && (
        <Handle
          type="target"
          position={Position.Top}
          isConnectable={false}
          className="mv-node__handle"
        />
      )}
      <div className="mv-node__top">
        <span className="mv-node__type">{node.op_type}</span>
        <span className="mv-node__category">{isModule ? 'MODULE' : meta.label}</span>
        {diffLabel && <span className="mv-node__diff">{diffLabel}</span>}
        {isModule && (
          <button
            type="button"
            className="mv-node__expand"
            onClick={(event) => {
              event.stopPropagation();
              toggleModule(node.id);
            }}
            onMouseDown={(event) => event.stopPropagation()}
            aria-label={`展开 ${node.name}`}
            title="展开模块"
          >
            <ChevronDown size={13} />
          </button>
        )}
      </div>
      <div className="mv-node__name">{node.name}</div>
      <div className="mv-node__foot">{footer}</div>
      {!isOutput && (
        <Handle
          type="source"
          position={Position.Bottom}
          isConnectable={false}
          className="mv-node__handle"
        />
      )}
    </div>
  );
}
