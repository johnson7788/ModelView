import rawConfig from '../config/moduleExplanations.json';

export interface ModuleExplanation {
  opTypes: readonly string[];
  label: string;
  summary: string;
  role: string;
  cues?: readonly string[];
  related?: readonly string[];
}

interface ModuleExplanationConfig {
  version: number;
  entries: ModuleExplanation[];
}

const config = rawConfig as ModuleExplanationConfig;
export const MODULE_EXPLANATION_ENTRIES = config.entries;

function normalizeOpType(opType: string): string {
  return opType
    .replace(/^.*::/, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '');
}

const explanationIndex = new Map<string, ModuleExplanation>();
for (const entry of MODULE_EXPLANATION_ENTRIES) {
  for (const opType of entry.opTypes) {
    const key = normalizeOpType(opType);
    if (!key) continue;
    explanationIndex.set(key, entry);
  }
}
const suffixKeys = [...explanationIndex.keys()]
  .filter((key) => key.length >= 5)
  .sort((left, right) => right.length - left.length);

/**
 * Find the configured plain-language explanation for an operator / module
 * op_type. Lookup ignores case, namespace prefixes and punctuation; names
 * such as `LlamaAttention` can also fall back to the generic `Attention`
 * entry. Unknown types return null so the UI does not invent an explanation.
 */
export function findModuleExplanation(opType: string): ModuleExplanation | null {
  const normalized = normalizeOpType(opType);
  if (!normalized) return null;
  const exact = explanationIndex.get(normalized);
  if (exact) return exact;
  const suffixKey = suffixKeys.find((key) => normalized.endsWith(key));
  return suffixKey ? (explanationIndex.get(suffixKey) ?? null) : null;
}
