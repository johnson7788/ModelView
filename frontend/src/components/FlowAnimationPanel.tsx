import { ArrowRight, ChevronDown, ChevronRight, Pause, Play, Workflow } from 'lucide-react';
import type { CSSProperties } from 'react';

import type { FlowPlayback } from '../lib/useFlowPlayback';

interface FlowAnimationPanelProps {
  playback: FlowPlayback;
  onSelectNode: (nodeId: string) => void;
}

export function FlowAnimationPanel({ playback, onSelectNode }: FlowAnimationPanelProps) {
  const { steps, index, playing, speed } = playback;
  const progress = steps.length > 1 ? (index / (steps.length - 1)) * 100 : 0;

  return (
    <section className="nv-panel flow-panel" aria-labelledby="flow-panel-title">
      <div className="flow-panel__head">
        <div className="flow-panel__title">
          <Workflow size={16} />
          <h2 id="flow-panel-title">执行流程动画</h2>
          <span className="nv-soft-chip">结构演示</span>
        </div>
        <div className="flow-controls">
          <button
            type="button"
            className="flow-play-square"
            onClick={playback.toggle}
            aria-label={playing ? '暂停流程动画' : '播放流程动画'}
            title={playing ? '暂停流程动画' : '播放流程动画'}
            disabled={steps.length < 2}
          >
            {playing ? (
              <Pause size={16} fill="currentColor" />
            ) : (
              <Play size={16} fill="currentColor" />
            )}
          </button>
          <button
            type="button"
            className="flow-controls__step"
            onClick={playback.next}
            aria-label="下一步"
            title="下一步"
          >
            <ChevronRight size={17} />
          </button>
          <label className="flow-speed">
            <select
              value={speed}
              onChange={(event) => playback.setSpeed(Number(event.target.value))}
              aria-label="流程动画速度"
            >
              <option value={0.5}>0.5×</option>
              <option value={1}>1.0×</option>
              <option value={1.5}>1.5×</option>
              <option value={2}>2.0×</option>
            </select>
            <ChevronDown size={13} aria-hidden="true" />
          </label>
        </div>
      </div>

      <div className="flow-steps">
        {steps.map((step, stepIndex) => (
          <div className="flow-step-wrap" key={step.id}>
            <button
              type="button"
              className={`flow-step flow-step--${step.tone} ${
                stepIndex === index ? 'is-active' : ''
              } ${stepIndex < index ? 'is-past' : ''}`}
              onClick={() => {
                playback.setIndex(stepIndex);
                onSelectNode(step.targetId);
              }}
              title={`${step.label} · ${step.sublabel}`}
            >
              <span className="flow-step__label">{step.label}</span>
              <span className="flow-step__sub">{step.sublabel}</span>
            </button>
            {stepIndex < steps.length - 1 && (
              <ArrowRight className="flow-arrow" size={19} aria-hidden="true" />
            )}
          </div>
        ))}
      </div>

      <div
        className="flow-timeline"
        style={
          {
            ['--flow-progress' as string]: `${progress}%`,
            ['--marker-inset' as string]: `${50 / Math.max(1, steps.length)}%`,
          } as CSSProperties
        }
      >
        <div className="flow-timeline__track">
          <span />
        </div>
        <div className="flow-timeline__labels">
          {steps.map((step, stepIndex) => (
            <button
              type="button"
              key={step.id}
              className={`flow-marker ${stepIndex <= index ? 'is-reached' : ''} ${
                stepIndex === index ? 'is-current' : ''
              }`}
              onClick={() => playback.setIndex(stepIndex)}
              aria-label={`跳到步骤 ${step.label}`}
              style={
                {
                  ['--marker-position' as string]: `${(stepIndex / Math.max(1, steps.length - 1)) * 100}%`,
                } as CSSProperties
              }
            >
              <i />
              <span>{step.label}</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
