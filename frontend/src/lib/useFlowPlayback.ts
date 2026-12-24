import { useCallback, useEffect, useMemo, useState } from 'react';

import { buildFlowSteps } from './modelInsight';
import type { ModelIR } from '../types/model';

/**
 * Shared structural storyboard playback for the 3D-ish stage and the bottom
 * flow panel. The steps come from model structure, not a real forward trace.
 */
export function useFlowPlayback(ir: ModelIR) {
  const steps = useMemo(() => buildFlowSteps(ir), [ir]);
  const initialIndex = useMemo(() => {
    const blockIndex = steps.findIndex((step) => step.tone === 'block');
    return blockIndex >= 0 ? blockIndex : 0;
  }, [steps]);
  const [index, setIndexState] = useState(initialIndex);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const count = steps.length;

  const setIndex = useCallback(
    (next: number) => {
      setIndexState(Math.min(Math.max(0, next), Math.max(0, count - 1)));
    },
    [count],
  );

  const next = useCallback(() => {
    if (!count) return;
    setIndexState((current) => (current + 1) % count);
  }, [count]);

  const previous = useCallback(() => {
    if (!count) return;
    setIndexState((current) => (current - 1 + count) % count);
  }, [count]);

  const first = useCallback(() => setIndexState(0), []);

  const last = useCallback(() => setIndexState(Math.max(0, count - 1)), [count]);

  const toggle = useCallback(() => {
    if (count < 2) return;
    setPlaying((current) => !current);
  }, [count]);

  const reset = useCallback(() => {
    setIndexState(initialIndex);
    setPlaying(false);
  }, [initialIndex]);

  useEffect(() => {
    if (!playing || count < 2) return;
    const timer = window.setInterval(
      () => {
        setIndexState((current) => (current + 1) % count);
      },
      Math.round(1400 / speed),
    );
    return () => window.clearInterval(timer);
  }, [playing, count, speed]);

  return {
    steps,
    index,
    count,
    playing,
    speed,
    setIndex,
    setSpeed,
    next,
    previous,
    first,
    last,
    toggle,
    reset,
  };
}

export type FlowPlayback = ReturnType<typeof useFlowPlayback>;
