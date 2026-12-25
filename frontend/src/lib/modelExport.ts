import { categoryMeta } from './category';
import { formatShape } from './format';
import {
  DIFF_STATUS_COLOR,
  projectVisibleEdgeStatus,
  type DiffOverlay,
  type DiffStatus,
} from './modelDiff';
import { layoutFlowGraph, nodeSize } from '../visualization/layouts/dagreLayout';
import type { ModelIR, ModelNode } from '../types/model';

export interface StructureSvgExport {
  svg: string;
  width: number;
  height: number;
}

const STATUS_LABEL: Record<DiffStatus, string> = {
  unchanged: 'SAME',
  added: 'ADDED',
  removed: 'REMOVED',
  modified: 'MODIFIED',
  uncertain: 'UNCERTAIN',
};

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function trimText(value: string, max: number): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

function nodeDetail(node: ModelNode): string {
  if (node.kind === 'module') {
    return `${node.children.length} children · ${node.category}`;
  }
  if (node.kind === 'io') {
    return `${node.io_role ?? 'io'} · ${formatShape(node.outputs[0]?.shape ?? node.inputs[0]?.shape ?? null)}`;
  }
  const shape = formatShape(node.outputs[0]?.shape ?? null);
  const params = node.parameters?.total ? ` · ${node.parameters.total} params` : '';
  return `${shape}${params}`;
}

/**
 * Build a self-contained, size-bounded SVG snapshot of the visible model
 * graph. It uses the exact same DAGRE visible layout as the React Flow canvas.
 */
export function buildStructureSvg(
  ir: ModelIR,
  expanded: Record<string, boolean>,
  overlay?: DiffOverlay,
): StructureSvgExport {
  const layout = layoutFlowGraph(ir, expanded);
  const visibleEdgeStatus = overlay ? projectVisibleEdgeStatus(ir, expanded, overlay) : null;
  const byId = new Map(layout.nodes.map((item) => [item.id, item]));
  const padding = 36;
  const headerHeight = 64;
  const legendHeight = 36;
  let maxX = 0;
  let maxY = 0;
  for (const item of layout.nodes) {
    const size = nodeSize(item.data.node);
    maxX = Math.max(maxX, item.position.x + size.width);
    maxY = Math.max(maxY, item.position.y + size.height);
  }
  const width = Math.max(900, Math.ceil(maxX + padding * 2 + 260));
  const height = Math.max(360, Math.ceil(maxY + padding * 2 + headerHeight + legendHeight));
  const offsetY = padding + headerHeight;

  const edgeMarkup = layout.edges
    .map((edge) => {
      const sourceItem = byId.get(edge.source);
      const targetItem = byId.get(edge.target);
      if (!sourceItem || !targetItem) return '';
      const sourceSize = nodeSize(sourceItem.data.node);
      const targetSize = nodeSize(targetItem.data.node);
      const sx = sourceItem.position.x + sourceSize.width / 2;
      const sy = sourceItem.position.y + sourceSize.height;
      const tx = targetItem.position.x + targetSize.width / 2;
      const ty = targetItem.position.y;
      const lift = Math.max(24, Math.abs(ty - sy) * 0.42);
      const status = visibleEdgeStatus?.[edge.id] ?? overlay?.edgeStatus[edge.id] ?? 'unchanged';
      const color = STATUS_LABEL[status] === 'SAME' ? '#4d8bd3' : DIFF_STATUS_COLOR[status];
      const dash = status === 'removed' ? ' stroke-dasharray="7 4"' : '';
      return `<path data-edge-id="${escapeXml(edge.id)}" data-diff-status="${status}" d="M ${sx.toFixed(1)} ${(sy + offsetY).toFixed(1)} C ${sx.toFixed(1)} ${(sy + offsetY + lift).toFixed(1)}, ${tx.toFixed(1)} ${(ty + offsetY - lift).toFixed(1)}, ${tx.toFixed(1)} ${(ty + offsetY).toFixed(1)}" fill="none" stroke="${color}" stroke-width="${status === 'unchanged' ? 1.4 : 2.1}" opacity="${status === 'unchanged' ? 0.55 : 0.95}"${dash} marker-end="url(#arrow-${escapeXml(status)})" />`;
    })
    .join('');

  const nodeMarkup = layout.nodes
    .map((item) => {
      const { node } = item.data;
      const size = nodeSize(node);
      const status = overlay?.nodeStatus[node.id] ?? 'unchanged';
      const color =
        status === 'unchanged' ? categoryMeta(node.category).color : DIFF_STATUS_COLOR[status];
      const x = item.position.x;
      const y = item.position.y + offsetY;
      const name = trimText(node.name, 29);
      const type = trimText(node.op_type, 22);
      return [
        `<g data-node-id="${escapeXml(node.id)}" data-diff-status="${status}">`,
        `<title>${escapeXml(`${node.name} · ${node.op_type} · ${node.category}`)}</title>`,
        `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${size.width}" height="${size.height}" rx="8" fill="#102a49" stroke="${color}" stroke-width="${status === 'unchanged' ? 1.5 : 2.4}" />`,
        `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="3" height="${size.height}" rx="2" fill="${color}" />`,
        `<text x="${(x + 12).toFixed(1)}" y="${(y + 20).toFixed(1)}" font-size="9" letter-spacing="0.6" fill="${color}">${escapeXml(type.toUpperCase())}</text>`,
        `<text x="${(x + 12).toFixed(1)}" y="${(y + 40).toFixed(1)}" font-size="13" font-weight="600" fill="#e6f6ff">${escapeXml(name)}</text>`,
        `<text x="${(x + 12).toFixed(1)}" y="${(y + 58).toFixed(1)}" font-size="9" fill="#82a9cc">${escapeXml(nodeDetail(node))}</text>`,
        status === 'unchanged'
          ? ''
          : `<text x="${(x + size.width - 9).toFixed(1)}" y="${(y + 18).toFixed(1)}" font-size="8" text-anchor="end" fill="${color}">${STATUS_LABEL[status]}</text>`,
        '</g>',
      ].join('');
    })
    .join('');

  const markers = (['unchanged', 'added', 'removed', 'modified', 'uncertain'] as DiffStatus[])
    .map((status) => {
      const color = status === 'unchanged' ? '#4d8bd3' : DIFF_STATUS_COLOR[status];
      return `<marker id="arrow-${status}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="${color}" /></marker>`;
    })
    .join('');

  const legend = (['added', 'removed', 'modified', 'uncertain'] as DiffStatus[])
    .map(
      (status, index) =>
        `<circle cx="${width - 396 + index * 94}" cy="31" r="4" fill="${DIFF_STATUS_COLOR[status]}" /><text x="${width - 386 + index * 94}" y="35" font-size="9" fill="#a9c7df">${STATUS_LABEL[status]}</text>`,
    )
    .join('');

  const svg = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeXml(`${ir.name} ${ir.version} 结构图`)}">`,
    '<defs>',
    '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#071b35"/><stop offset="1" stop-color="#040d1b"/></linearGradient>',
    markers,
    '</defs>',
    '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }</style>',
    `<rect width="${width}" height="${height}" fill="url(#bg)" />`,
    `<text x="${padding}" y="30" font-size="18" font-weight="650" fill="#eefaff">ModelView Studio · ${escapeXml(trimText(ir.name, 46))} ${escapeXml(ir.version)}</text>`,
    `<text x="${padding}" y="50" font-size="9" fill="#84a9c9">${ir.framework.toUpperCase()} · ${ir.summary.node_count} OPS · ${ir.summary.module_count} MODULES · ${ir.summary.edge_count} EDGES · ${ir.summary.total_parameters.toLocaleString('en-US')} PARAMS</text>`,
    overlay ? legend : '',
    `<g transform="translate(0 0)">`,
    edgeMarkup,
    nodeMarkup,
    '</g>',
    `<text x="${padding}" y="${height - 18}" font-size="8" fill="#5e809f">ModelView Studio static structure export · not runtime activations${overlay ? ' · diff overlay' : ''}</text>`,
    '</svg>',
  ].join('');
  return { svg, width, height };
}

export function svgToPngBlob(exported: StructureSvgExport, scale = 1.5): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const blob = new Blob([exported.svg], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const image = new Image();
    image.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(exported.width * scale));
        canvas.height = Math.max(1, Math.round(exported.height * scale));
        const context = canvas.getContext('2d');
        if (!context) throw new Error('Canvas 2D context unavailable');
        context.fillStyle = '#06162c';
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        canvas.toBlob((png) => {
          URL.revokeObjectURL(url);
          if (!png) reject(new Error('PNG encoding failed'));
          else resolve(png);
        }, 'image/png');
      } catch (error) {
        URL.revokeObjectURL(url);
        reject(error);
      }
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not load SVG for PNG export'));
    };
    image.src = url;
  });
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function serializeModelIr(ir: ModelIR): string {
  return JSON.stringify(ir, null, 2);
}

export interface ModelIrValidation {
  ok: boolean;
  errors: string[];
  nodeCount: number;
  moduleCount: number;
  edgeCount: number;
  parameterCount: number;
}

export function validateModelIrContract(ir: ModelIR): string[] {
  const errors: string[] = [];
  if (!ir.schema_version) errors.push('schema_version missing');
  if (!ir.model_id) errors.push('model_id missing');
  if (!Array.isArray(ir.nodes) || !Array.isArray(ir.edges)) errors.push('nodes/edges missing');
  const ids = new Set<string>();
  for (const node of ir.nodes ?? []) {
    if (ids.has(node.id)) errors.push(`duplicate node id: ${node.id}`);
    ids.add(node.id);
  }
  for (const edge of ir.edges ?? []) {
    if (!ids.has(edge.source)) errors.push(`edge ${edge.id} source missing`);
    if (!ids.has(edge.target)) errors.push(`edge ${edge.id} target missing`);
  }
  const summary = ir.summary;
  if (!summary) {
    errors.push('summary missing');
  } else {
    if (summary.node_count !== ir.nodes.filter((node) => node.kind === 'op').length) {
      errors.push('summary.node_count mismatch');
    }
    if (summary.module_count !== ir.nodes.filter((node) => node.kind === 'module').length) {
      errors.push('summary.module_count mismatch');
    }
    if (summary.edge_count !== ir.edges.length) errors.push('summary.edge_count mismatch');
    if (summary.parameter_count !== ir.parameters.length) {
      errors.push('summary.parameter_count mismatch');
    }
    if (summary.input_count !== ir.inputs.length) errors.push('summary.input_count mismatch');
    if (summary.output_count !== ir.outputs.length) errors.push('summary.output_count mismatch');
    const total = ir.parameters.reduce((sum, item) => sum + item.count, 0);
    if (summary.total_parameters !== total) errors.push('summary.total_parameters mismatch');
  }
  return errors;
}

export function validateExportRoundTrip(original: ModelIR, jsonText: string): ModelIrValidation {
  const errors: string[] = [];
  let parsed: ModelIR;
  try {
    parsed = JSON.parse(jsonText) as ModelIR;
  } catch {
    return {
      ok: false,
      errors: ['exported JSON does not parse'],
      nodeCount: 0,
      moduleCount: 0,
      edgeCount: 0,
      parameterCount: 0,
    };
  }
  errors.push(...validateModelIrContract(parsed));
  if (JSON.stringify(parsed) !== JSON.stringify(original)) {
    errors.push('JSON round-trip differs from live Model IR');
  }
  return {
    ok: errors.length === 0,
    errors,
    nodeCount: parsed.nodes.length,
    moduleCount: parsed.nodes.filter((node) => node.kind === 'module').length,
    edgeCount: parsed.edges.length,
    parameterCount: parsed.parameters.length,
  };
}
