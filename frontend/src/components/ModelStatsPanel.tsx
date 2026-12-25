import { useMemo } from 'react';

import { formatCompactNumber, formatInteger } from '../lib/format';
import { parameterDistribution } from '../lib/modelInsight';
import type { ModelIR } from '../types/model';

export function ModelStatsPanel({ ir }: { ir: ModelIR }) {
  const slices = useMemo(() => parameterDistribution(ir), [ir]);
  const derived = ir.format === 'architecture';
  const total = slices.reduce((sum, slice) => sum + slice.count, 0);
  const cumulative = slices.map((_, index) =>
    slices.slice(0, index + 1).reduce((sum, slice) => sum + slice.percent, 0),
  );
  const stops = slices.map((slice, index) => {
    const end = cumulative[index];
    return `${slice.color} ${(end - slice.percent).toFixed(2)}% ${end.toFixed(2)}%`;
  });
  const background =
    stops.length > 0
      ? `conic-gradient(from 178deg, ${stops.join(', ')})`
      : 'conic-gradient(#1b3857 0 100%)';

  return (
    <section className="nv-panel stats-panel" aria-labelledby="stats-panel-title">
      <h2 id="stats-panel-title">模型统计</h2>
      {derived && (
        <span className="stats-derived-note" title="由 config.json 字段估算，未读取权重张量">
          配置估算
        </span>
      )}
      <div className="stats-tabs" role="tablist" aria-label="模型统计视图">
        <button type="button" role="tab" aria-selected="true" className="is-active">
          参数分布
        </button>
        <button
          type="button"
          role="tab"
          aria-selected="false"
          disabled
          title="层级对比将在后续版本开放"
        >
          层级对比
        </button>
        <button
          type="button"
          role="tab"
          aria-selected="false"
          disabled
          title="计算量分析将在后续版本开放"
        >
          计算量
        </button>
      </div>

      <div className="stats-body">
        <div
          className="stats-donut"
          style={{ background }}
          role="img"
          aria-label={`${derived ? '估算' : ''}参数分布，共 ${formatInteger(total)} 个参数`}
        >
          <div className="stats-donut__hole">
            <strong title={formatInteger(total)}>{formatCompactNumber(total)}</strong>
            <span>{derived ? '估算参数' : '参数'}</span>
          </div>
        </div>
        <ul className="stats-legend">
          {slices.map((slice) => (
            <li key={slice.id} title={`${slice.label} · ${formatInteger(slice.count)} 参数`}>
              <i style={{ backgroundColor: slice.color, boxShadow: `0 0 10px ${slice.color}` }} />
              <span>{slice.label}</span>
              <strong>{slice.percent.toFixed(1)}%</strong>
            </li>
          ))}
          {slices.length === 0 && (
            <li className="stats-legend__empty">暂无可归属到顶层模块的参数</li>
          )}
        </ul>
      </div>
    </section>
  );
}
