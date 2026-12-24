import { Download, RotateCcw, Save } from 'lucide-react';
import { useState } from 'react';

import {
  buildStructureSvg,
  downloadBlob,
  serializeModelIr,
  svgToPngBlob,
  validateExportRoundTrip,
} from '../lib/modelExport';
import {
  loadWorkspaceSnapshot,
  planWorkspaceRestore,
  saveWorkspaceSnapshot,
  type WorkspaceSnapshot,
  type WorkspaceView,
} from '../lib/workspacePersistence';
import { useWorkspaceStore } from '../stores/workspaceStore';
import type { ModelIR } from '../types/model';

interface WorkspaceToolbarProps {
  ir: ModelIR;
  viewMode: WorkspaceView;
  onViewModeChange: (view: WorkspaceView) => void;
}

function safeFilenamePart(value: string): string {
  return (
    value
      .replace(/[^a-zA-Z0-9._-]+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 44) || 'model'
  );
}

function viewLabel(view: WorkspaceView): string {
  return {
    '2d': '2D 结构',
    '3d': '3D 结构',
    trace: '动态演示',
    analysis: '计算分析',
  }[view];
}

export function WorkspaceToolbar({ ir, viewMode, onViewModeChange }: WorkspaceToolbarProps) {
  const [snapshot, setSnapshot] = useState<WorkspaceSnapshot | null>(() =>
    loadWorkspaceSnapshot(ir.model_id),
  );
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState<'svg' | 'png' | 'json' | null>(null);
  const baseName = `ModelView-${safeFilenamePart(ir.name)}-${safeFilenamePart(ir.version)}`;

  async function exportSvg() {
    setBusy('svg');
    try {
      const result = buildStructureSvg(ir, useWorkspaceStore.getState().expandedModules);
      downloadBlob(
        new Blob([result.svg], { type: 'image/svg+xml;charset=utf-8' }),
        `${baseName}-structure.svg`,
      );
      setNotice(
        `SVG 已导出 · ${result.width} × ${result.height} · ${ir.summary.node_count} 个算子`,
      );
    } catch (error) {
      setNotice(`SVG 导出失败：${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setBusy(null);
    }
  }

  async function exportPng() {
    setBusy('png');
    try {
      const result = buildStructureSvg(ir, useWorkspaceStore.getState().expandedModules);
      const png = await svgToPngBlob(result);
      downloadBlob(png, `${baseName}-structure.png`);
      setNotice(
        `PNG 已导出 · ${Math.round(result.width * 1.5)} × ${Math.round(result.height * 1.5)}`,
      );
    } catch (error) {
      setNotice(`PNG 导出失败：${error instanceof Error ? error.message : String(error)}`);
    } finally {
      setBusy(null);
    }
  }

  function exportJson() {
    setBusy('json');
    try {
      const json = serializeModelIr(ir);
      const validation = validateExportRoundTrip(ir, json);
      if (!validation.ok) {
        setNotice(`结构 JSON 校验失败：${validation.errors.slice(0, 2).join('；')}`);
        return;
      }
      downloadBlob(
        new Blob([json], { type: 'application/json;charset=utf-8' }),
        `${baseName}-structure.json`,
      );
      setNotice(
        `结构 JSON 已导出并校验 ✓ ${validation.nodeCount} 节点 / ${validation.edgeCount} 边 / ${validation.parameterCount} 个参数张量`,
      );
    } finally {
      setBusy(null);
    }
  }

  function saveWorkspace() {
    const state = useWorkspaceStore.getState();
    const saved = saveWorkspaceSnapshot(ir, {
      view: viewMode,
      selectedNodeId: state.selectedNodeId,
      expandedModules: state.expandedModules,
    });
    if (!saved) {
      setNotice('浏览器无法写入本地工作区快照。');
      return;
    }
    setSnapshot(saved);
    const selected = state.selectedNodeId
      ? (ir.nodes.find((node) => node.id === state.selectedNodeId)?.name ?? state.selectedNodeId)
      : '无选中';
    setNotice(
      `工作区已保存 · ${ir.name} ${ir.version} · ${viewLabel(viewMode)} · ${Object.keys(saved.layout.expanded_modules).length} 个展开 · ${selected}`,
    );
  }

  function restoreWorkspace() {
    if (!snapshot) {
      setNotice('没有可恢复的工作区快照。');
      return;
    }
    const plan = planWorkspaceRestore(snapshot, ir);
    if (!plan.ok || !plan.view) {
      setNotice(plan.error ?? '快照无法恢复。');
      return;
    }
    const store = useWorkspaceStore.getState();
    store.setExpandedModules(plan.expandedModules ?? {});
    store.selectNode(plan.selectedNodeId ?? null);
    onViewModeChange(plan.view);
    const selected = plan.selectedNodeId
      ? (ir.nodes.find((node) => node.id === plan.selectedNodeId)?.name ?? plan.selectedNodeId)
      : '无选中';
    setNotice(
      `工作区已恢复 · ${ir.name} ${ir.version} · ${viewLabel(plan.view)} · ${Object.keys(plan.expandedModules ?? {}).length} 个展开 · ${selected}`,
    );
  }

  return (
    <div
      className="nv-workspace-tools"
      data-workspace-view={viewMode}
      data-workspace-saved={snapshot ? 'true' : 'false'}
    >
      <span className="nv-workspace-tools__label">EXPORT</span>
      <button
        type="button"
        aria-label="导出 SVG"
        title="按当前可见布局导出 SVG 结构图"
        onClick={() => void exportSvg()}
        disabled={busy !== null}
      >
        <Download size={13} /> SVG
      </button>
      <button
        type="button"
        aria-label="导出 PNG"
        title="按当前可见布局导出 1.5× PNG 结构图"
        onClick={() => void exportPng()}
        disabled={busy !== null}
      >
        <Download size={13} /> PNG
      </button>
      <button
        type="button"
        aria-label="导出结构 JSON"
        title="导出 Model IR JSON，并与当前 Model IR 做往返一致性校验"
        onClick={exportJson}
        disabled={busy !== null}
      >
        <Download size={13} /> JSON
      </button>
      <span className="nv-workspace-tools__divider" />
      <button
        type="button"
        aria-label="保存工作区"
        title="保存模型版本、当前视图、展开布局与选中节点"
        onClick={saveWorkspace}
      >
        <Save size={13} /> 保存
      </button>
      <button
        type="button"
        aria-label="恢复工作区"
        title="恢复已保存的模型版本、视图、布局与选中节点"
        onClick={restoreWorkspace}
        disabled={!snapshot}
      >
        <RotateCcw size={13} /> 恢复
      </button>
      {notice && (
        <span className="nv-workspace-tools__notice" role="status" data-workspace-notice={notice}>
          {notice}
        </span>
      )}
    </div>
  );
}
