import { buildModelDiff } from '../lib/modelDiff';
import type { ModelIR } from '../types/model';

interface DiffWorkerRequest {
  id: number;
  left: ModelIR;
  right: ModelIR;
}

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<DiffWorkerRequest>) => void) | null;
  postMessage: (message: unknown) => void;
};

scope.onmessage = (event) => {
  const { id, left, right } = event.data;
  try {
    scope.postMessage({ id, diff: buildModelDiff(left, right) });
  } catch (error) {
    scope.postMessage({
      id,
      error: error instanceof Error ? error.message : String(error),
    });
  }
};

export {};
