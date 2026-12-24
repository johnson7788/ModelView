import type { ShapeDim, TensorSpec } from '../types/model';

export function formatShape(shape: ShapeDim[] | null): string {
  if (shape === null) return '未知形状';
  if (shape.length === 0) return '标量 ()';
  return `[${shape.map((dim) => (dim === null ? '?' : String(dim))).join(', ')}]`;
}

export function formatTensor(tensor: TensorSpec): string {
  return `${tensor.dtype} ${formatShape(tensor.shape)}`;
}

export function formatCompactNumber(value: number): string {
  if (value >= 1_000_000_000) return `${trim(value / 1_000_000_000)}B`;
  if (value >= 1_000_000) return `${trim(value / 1_000_000)}M`;
  if (value >= 1_000) return `${trim(value / 1_000)}K`;
  return String(value);
}

function trim(value: number): string {
  return value.toFixed(1).replace(/\.0$/, '');
}

export function formatInteger(value: number): string {
  return new Intl.NumberFormat('zh-CN').format(value);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${trim(bytes / 1024)} KB`;
  return `${trim(bytes / (1024 * 1024))} MB`;
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(date);
}

export function shortHash(value: string, length = 8): string {
  return value.length > length ? value.slice(0, length) : value;
}
