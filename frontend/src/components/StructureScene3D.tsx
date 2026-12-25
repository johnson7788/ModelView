import {
  ArrowRight,
  Box,
  ChevronFirst,
  ChevronRight,
  ChevronsRight,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import { useMemo, useRef, useState, type CSSProperties } from 'react';

import { formatCompactNumber } from '../lib/format';
import { indexNodes } from '../lib/graph';
import { orderedTopLevelNodes } from '../lib/modelInsight';
import type { FlowPlayback } from '../lib/useFlowPlayback';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR, ModelNode, TensorSpec } from '../types/model';

interface StructureScene3DProps {
  ir: ModelIR;
  playback: FlowPlayback;
}

const STACK_TONES = ['cyan', 'violet', 'green', 'pink'] as const;

function parenthesisShape(tensor: TensorSpec | undefined): string {
  if (!tensor) return '—';
  if (tensor.shape === null) return '未知形状';
  if (tensor.shape.length === 0) return '()';
  return `(${tensor.shape.map((dim) => (dim === null ? '?' : String(dim))).join(', ')})`;
}

function topAncestor(nodeId: string, byId: Map<string, ModelNode>): ModelNode | undefined {
  let node = byId.get(nodeId);
  while (node?.parent_id) node = byId.get(node.parent_id);
  return node;
}

function StackGroup({
  group,
  index,
  active,
  onSelect,
}: {
  group: ModelNode;
  index: number;
  active: boolean;
  onSelect: (nodeId: string) => void;
}) {
  const tone = STACK_TONES[index % STACK_TONES.length];
  const plateCount = Math.min(Math.max(group.children.length, 5), 14);
  return (
    <div
      className={`scene3d__group ${active ? 'is-active' : ''}`}
      data-tone={tone}
      data-group-id={group.id}
    >
      <div className="scene3d__group-caption">
        <strong>{group.name}</strong>
        <span>({group.children.length} 节点)</span>
      </div>
      <span className="scene3d__bracket" aria-hidden="true" />
      <button
        type="button"
        className="scene3d__stack"
        onClick={() => onSelect(group.id)}
        title={`${group.name} · ${formatCompactNumber(group.parameters?.total ?? 0)} 参数`}
        aria-label={`选择 ${group.name}`}
      >
        {Array.from({ length: plateCount }, (_, plate) => {
          const distance = plate / Math.max(1, plateCount - 1);
          return (
            <span
              key={plate}
              className={`scene3d__plate ${plate === plateCount - 1 ? 'is-front' : ''}`}
              style={
                {
                  '--plate-index': plate,
                  '--plate-depth': plate - plateCount + 1,
                  '--plate-alpha': (0.18 + distance * 0.82).toFixed(3),
                } as CSSProperties
              }
            />
          );
        })}
        <span className="scene3d__stack-aura" aria-hidden="true" />
      </button>
    </div>
  );
}

function SceneTerminal({
  node,
  kind,
  active,
  onSelect,
}: {
  node: ModelNode | undefined;
  kind: 'input' | 'output';
  active: boolean;
  onSelect: (nodeId: string) => void;
}) {
  if (!node) return null;
  const tensor = kind === 'input' ? node.outputs[0] : node.inputs[0];
  const label = kind === 'input' ? 'Input' : 'Output';
  return (
    <div className={`scene3d__terminal scene3d__terminal--${kind} ${active ? 'is-active' : ''}`}>
      <div className="scene3d__terminal-caption">
        <strong>{label}</strong>
        <span>{parenthesisShape(tensor)}</span>
      </div>
      <button
        type="button"
        className="scene3d__tensor-plate"
        onClick={() => onSelect(node.id)}
        aria-label={`选择 ${label} 节点 ${node.name}`}
        title={`${node.name} · ${tensor?.dtype ?? 'unknown'}`}
      >
        {kind === 'input' ? (
          <span className="scene3d__tensor-grid" aria-hidden="true">
            {Array.from({ length: 16 }, (_, cell) => (
              <i key={cell} style={{ opacity: (0.38 + (cell % 5) * 0.13).toFixed(2) }} />
            ))}
          </span>
        ) : (
          <span className="scene3d__tensor-dots" aria-hidden="true">
            {['#63c9ff', '#45d6bc', '#9a81ff', '#f7a65d', '#eb7ee0', '#45dcc1'].map(
              (color, dot) => (
                <i key={dot} style={{ backgroundColor: color, boxShadow: `0 0 12px ${color}` }} />
              ),
            )}
          </span>
        )}
      </button>
    </div>
  );
}

export function ScenePlaybackBar({ playback }: { playback: FlowPlayback }) {
  const { index, count, playing } = playback;
  const progress = count > 1 ? (index / (count - 1)) * 100 : 0;
  return (
    <div className="scene3d__transport">
      <button
        type="button"
        className="scene3d__play"
        onClick={playback.toggle}
        aria-label={playing ? '暂停结构演示' : '播放结构演示'}
        title={playing ? '暂停结构演示' : '播放结构演示'}
        disabled={count < 2}
      >
        {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
      </button>
      <input
        className="scene3d__range"
        type="range"
        min={0}
        max={Math.max(0, count - 1)}
        step={1}
        value={index}
        onChange={(event) => playback.setIndex(Number(event.target.value))}
        aria-label="结构演示步骤"
        style={{ ['--range-progress' as string]: `${progress}%` }}
      />
      <span className="scene3d__step-count">
        {count ? index + 1 : 0} / {count}
      </span>
      <div className="scene3d__step-buttons">
        <button type="button" onClick={playback.previous} aria-label="上一步" title="上一步">
          <ChevronFirst size={17} />
        </button>
        <button type="button" onClick={playback.next} aria-label="下一步" title="下一步">
          <ChevronRight size={17} />
        </button>
        <button type="button" onClick={playback.last} aria-label="最后一步" title="最后一步">
          <ChevronsRight size={17} />
        </button>
      </div>
    </div>
  );
}

export function StructureScene3D({ ir, playback }: StructureScene3DProps) {
  const selectedNodeId = useWorkspaceStore((state) => state.selectedNodeId);
  const selectNode = useWorkspaceStore((state) => state.selectNode);
  const [turn, setTurn] = useState(0);
  const sceneRef = useRef<HTMLDivElement>(null);
  const byId = useMemo(() => indexNodes(ir), [ir]);
  const top = useMemo(() => orderedTopLevelNodes(ir), [ir]);
  const input = top.find((node) => node.kind === 'io' && node.io_role === 'input');
  const output = top.find((node) => node.kind === 'io' && node.io_role === 'output');
  const blockModules = top.filter((node) => node.kind === 'module' && node.category === 'block');
  const groups = blockModules.length ? blockModules : top.filter((node) => node.kind === 'module');
  const activeTopId = selectedNodeId ? topAncestor(selectedNodeId, byId)?.id : undefined;

  function toggleTurn() {
    setTurn((current) => (current + 1) % 3);
  }

  function resetScene() {
    setTurn(0);
    playback.reset();
  }

  function goFullscreen() {
    if (sceneRef.current?.requestFullscreen) {
      void sceneRef.current.requestFullscreen().catch(() => undefined);
    }
  }

  return (
    <div className={`scene3d scene3d--turn-${turn}`} ref={sceneRef}>
      <div className="scene3d__toolbar" aria-label="3D 结构工具">
        <button type="button" onClick={toggleTurn} aria-label="切换结构视角" title="切换结构视角">
          <Box size={17} />
        </button>
        <button
          type="button"
          onClick={resetScene}
          aria-label="重置视角与演示步骤"
          title="重置视角与演示步骤"
        >
          <RotateCcw size={17} />
        </button>
        <button type="button" onClick={goFullscreen} aria-label="全屏查看结构" title="全屏查看结构">
          <Maximize2 size={17} />
        </button>
      </div>

      <div className="scene3d__stage">
        <SceneTerminal
          node={input}
          kind="input"
          active={activeTopId === input?.id}
          onSelect={selectNode}
        />
        <ArrowRight className="scene3d__arrow" size={26} strokeWidth={1.35} aria-hidden="true" />

        {groups.length === 0 ? (
          <div className="scene3d__empty">
            <strong>未识别到可展开的语义模块</strong>
            <span>切换 2D 结构图查看完整算子连接。</span>
          </div>
        ) : (
          groups.map((group, index) => (
            <div className="scene3d__group-flow" key={group.id}>
              <StackGroup
                group={group}
                index={index}
                active={activeTopId === group.id}
                onSelect={selectNode}
              />
              {index < groups.length - 1 && (
                <ArrowRight
                  className="scene3d__arrow"
                  size={26}
                  strokeWidth={1.35}
                  aria-hidden="true"
                />
              )}
            </div>
          ))
        )}

        <ArrowRight className="scene3d__arrow" size={26} strokeWidth={1.35} aria-hidden="true" />
        <SceneTerminal
          node={output}
          kind="output"
          active={activeTopId === output?.id}
          onSelect={selectNode}
        />
      </div>

      <ScenePlaybackBar playback={playback} />
    </div>
  );
}
