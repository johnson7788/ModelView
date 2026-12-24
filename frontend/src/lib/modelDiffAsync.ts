import { buildModelDiff, type ModelDiff } from './modelDiff';
import type { ModelIR } from '../types/model';

/** Above this combined visible-node count, keep diffing off the UI thread. */
export const MODEL_DIFF_WORKER_NODE_THRESHOLD = 600;

export function shouldUseModelDiffWorker(left: ModelIR, right: ModelIR): boolean {
  return left.nodes.length + right.nodes.length >= MODEL_DIFF_WORKER_NODE_THRESHOLD;
}

interface WorkerReply {
  id: number;
  diff?: ModelDiff;
  error?: string;
}

let requestSequence = 0;

export function buildModelDiffAsync(
  left: ModelIR,
  right: ModelIR,
  signal?: AbortSignal,
): Promise<ModelDiff> {
  if (!signal?.aborted && !shouldUseModelDiffWorker(left, right)) {
    return Promise.resolve(buildModelDiff(left, right));
  }
  if (typeof Worker === 'undefined') {
    return Promise.reject(new Error('Web Worker is unavailable for large model diff'));
  }
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Model diff aborted', 'AbortError'));
  }

  const id = ++requestSequence;
  const worker = new Worker(new URL('../workers/modelDiff.worker.ts', import.meta.url), {
    type: 'module',
  });
  return new Promise<ModelDiff>((resolve, reject) => {
    const cleanup = () => {
      worker.terminate();
      signal?.removeEventListener('abort', onAbort);
    };
    const onAbort = () => {
      cleanup();
      reject(new DOMException('Model diff aborted', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      if (event.data.id !== id) return;
      cleanup();
      if (event.data.error) reject(new Error(event.data.error));
      else if (event.data.diff) resolve(event.data.diff);
      else reject(new Error('Model diff worker returned no diff'));
    };
    worker.onerror = (event) => {
      cleanup();
      reject(new Error(event.message || 'Model diff worker failed'));
    };
    worker.postMessage({ id, left, right });
  });
}
