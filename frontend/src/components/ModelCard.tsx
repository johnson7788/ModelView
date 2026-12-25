import { ArrowUpRight, Box, CircleAlert, LoaderCircle, RotateCcw, Trash2 } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';

import {
  formatBytes,
  formatCompactNumber,
  formatDate,
  formatInteger,
  shortHash,
} from '../lib/format';
import type { ModelRecord } from '../types/model';

interface ModelCardProps {
  record: ModelRecord;
  index: number;
  busy: boolean;
  onParse: (modelId: string) => void;
  onDelete: (modelId: string) => void;
}

const STATUS_COPY = {
  uploaded: '待解析',
  parsing: '解析中',
  parsed: '已解析',
  failed: '解析失败',
} as const;

export function ModelCard({ record, index, busy, onParse, onDelete }: ModelCardProps) {
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const summary = record.summary;
  const isDerivedArchitecture = record.format === 'architecture';
  const isParsing = record.parse_status === 'parsing';
  const isParsed = record.parse_status === 'parsed';
  const isFailed = record.parse_status === 'failed';

  return (
    <article className={`model-card model-card--${record.parse_status}`}>
      <header className="model-card__top">
        <div className="model-card__statuses">
          <span className={`nv-status nv-status--${record.parse_status}`}>
            <i />
            {isDerivedArchitecture && isParsed ? '配置已推导' : STATUS_COPY[record.parse_status]}
          </span>
          {isDerivedArchitecture && (
            <span className="nv-derived-badge" title="由 config.json 推导，未加载权重">
              CONFIG · 无权重
            </span>
          )}
        </div>
        <span className="model-card__index">MODEL / {String(index + 1).padStart(2, '0')}</span>
      </header>

      <div className="model-card__main">
        <div className="model-card__titles">
          <h3>{record.name}</h3>
          <div className="model-card__subline">
            <span className="version-chip">{record.version}</span>
            <span>{isDerivedArchitecture ? 'CONFIG → GRAPH' : record.format.toUpperCase()}</span>
            <span>{formatBytes(record.file_size)}</span>
          </div>
        </div>
        <span className="model-card__orb" aria-hidden="true">
          <Box size={22} />
        </span>
      </div>

      {isParsing && (
        <div className="model-card__progress" aria-label="正在解析模型">
          <span />
        </div>
      )}

      <div className="model-card__metrics">
        <div>
          <span>{isDerivedArchitecture ? '逻辑节点' : '算子'}</span>
          <strong>{summary ? formatInteger(summary.node_count) : '—'}</strong>
        </div>
        <div>
          <span>模块</span>
          <strong>{summary ? formatInteger(summary.module_count) : '—'}</strong>
        </div>
        <div>
          <span>{isDerivedArchitecture ? '参数估算' : '参数'}</span>
          <strong title={summary ? `${formatInteger(summary.total_parameters)} 个` : undefined}>
            {summary ? formatCompactNumber(summary.total_parameters) : '—'}
          </strong>
        </div>
      </div>

      {isFailed && (
        <p className="model-card__error" role="alert">
          <CircleAlert size={15} />
          <span>{record.parse_error?.message ?? '模型解析失败，请重试。'}</span>
          {record.parse_error?.code && (
            <code className="model-card__error-code">{record.parse_error.code}</code>
          )}
        </p>
      )}

      <div className="model-card__meta">
        <span title={record.original_filename}>{record.original_filename}</span>
        <span title={`SHA-256 ${record.sha256}`}>#{shortHash(record.sha256)}</span>
        <span>{formatDate(record.created_at)}</span>
      </div>

      <footer className="model-card__actions">
        {isParsed && (
          <Link
            to={`/models/${record.id}`}
            className="nv-button nv-button--primary nv-button--small"
          >
            {isDerivedArchitecture ? '打开架构' : '打开结构'} <ArrowUpRight size={15} />
          </Link>
        )}
        {(isFailed || record.parse_status === 'uploaded') && (
          <button
            type="button"
            className="nv-button nv-button--primary nv-button--small"
            onClick={() => onParse(record.id)}
            disabled={busy}
          >
            {busy ? <LoaderCircle size={15} className="spin" /> : <RotateCcw size={15} />}
            {isFailed ? '重试解析' : '开始解析'}
          </button>
        )}
        {isParsing && (
          <span className="model-card__parsing-copy">
            <LoaderCircle size={15} className="spin" /> 正在构建模型结构…
          </span>
        )}

        <div className="model-card__actions-end">
          {confirmingDelete ? (
            <div className="model-card__confirm">
              <span>删除模型和结构缓存？</span>
              <button
                type="button"
                className="nv-text-button nv-text-button--danger"
                onClick={() => {
                  setConfirmingDelete(false);
                  onDelete(record.id);
                }}
                disabled={busy}
              >
                确认
              </button>
              <button
                type="button"
                className="nv-text-button"
                onClick={() => setConfirmingDelete(false)}
              >
                取消
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="nv-icon-button nv-icon-button--quiet"
              onClick={() => setConfirmingDelete(true)}
              aria-label={`删除 ${record.name}`}
              disabled={busy || isParsing}
            >
              <Trash2 size={15} />
            </button>
          )}
        </div>
      </footer>
    </article>
  );
}
