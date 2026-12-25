import { ExternalLink, Info, Layers } from 'lucide-react';

import { providerLabel, hubArchitectureInfo } from '../lib/hubArchitecture';
import { formatBytes, formatCompactNumber, formatInteger } from '../lib/format';
import type { ModelIR } from '../types/model';

function formatStorage(bytes: number): string {
  if (bytes >= 1_000_000_000_000) return `${(bytes / 1_000_000_000_000).toFixed(2)} TB`;
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(1)} GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`;
  if (bytes >= 1_000) return `${(bytes / 1_000).toFixed(1)} KB`;
  return `${bytes} B`;
}

export function ArchitectureSourceBanner({ ir }: { ir: ModelIR }) {
  const info = hubArchitectureInfo(ir);
  if (!info) return null;
  const estimate = info.parameter_estimate;
  const index = info.index;
  const weightFiles = index?.shard_count ?? info.weights.file_count;
  const metrics = [
    `${formatInteger(info.layer_count)} 层`,
    `hidden ${formatInteger(info.hidden_size)}`,
    `${formatInteger(info.attention_heads)} 头${info.kv_heads !== info.attention_heads ? ` · KV ${formatInteger(info.kv_heads)}` : ''}`,
    info.expert_count
      ? `MoE ${formatInteger(info.expert_count)} · top-${formatInteger(info.active_experts ?? 0)}${info.shared_experts ? ` · shared ${formatInteger(info.shared_experts)}` : ''}`
      : info.attention_type,
    `vocab ${formatInteger(info.vocab_size)}`,
    ...(info.vision ? [`视觉塔 ${formatInteger(info.vision.layer_count)} 层`] : []),
  ];
  const weightsLabel =
    info.weights.bytes === null
      ? '权重未下载'
      : `${weightFiles ? `${formatInteger(weightFiles)} 个分片 · ` : ''}${formatStorage(info.weights.bytes)} 权重未下载`;

  return (
    <section
      className="architecture-source"
      aria-label="配置推导来源"
      data-architecture-source="config_derived"
    >
      <div className="architecture-source__top">
        <div className="architecture-source__title">
          <span className="architecture-source__badge">
            <Layers size={12} /> 配置推导 · 未加载权重
          </span>
          <strong>
            {info.family} · {info.architectures[0] ?? info.model_type}
          </strong>
        </div>
        <a
          className="architecture-source__link"
          href={info.source_url}
          target="_blank"
          rel="noreferrer"
        >
          {providerLabel(info.provider)} · {info.repo_id} <ExternalLink size={11} />
        </a>
      </div>
      <div className="architecture-source__metrics">
        {metrics.map((metric) => (
          <span key={metric}>{metric}</span>
        ))}
        <span className="is-emphasis">
          ≈ {formatCompactNumber(estimate.total)} 参数
          {estimate.active !== estimate.total
            ? ` · 激活 ≈ ${formatCompactNumber(estimate.active)}`
            : ''}
        </span>
        <span>{weightsLabel}</span>
      </div>
      <details className="architecture-source__details">
        <summary>
          <Info size={12} /> 配置依据与统计口径
        </summary>
        <div className="architecture-source__details-body">
          <p>
            数据来自 <code>config.json</code>
            {index ? ` 与 ${index.filename}（${formatInteger(index.tensor_count)} 个张量名）` : ''}
            ，而不是加载权重张量得到的结构。模型代码仅列出候选、未执行。
          </p>
          <div className="architecture-source__features">
            {info.features.map((feature) => (
              <span key={feature}>{feature}</span>
            ))}
          </div>
          <ul>
            {info.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
          <p className="architecture-source__files">
            已读取：
            {(info.downloaded_files.length ? info.downloaded_files : ['config.json']).join(' · ')}
            {index ? ` · ${formatBytes(index.bytes)}` : ''}。权重文件未下载。
          </p>
        </div>
      </details>
    </section>
  );
}
