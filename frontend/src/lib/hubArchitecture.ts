import type { ArchitectureImportInfo, ModelIR } from '../types/model';

/** Return the config-derived provenance record, if this IR came from a hub config. */
export function hubArchitectureInfo(ir: ModelIR): ArchitectureImportInfo | null {
  const value = ir.metadata.architecture_import;
  if (!value || value.source_kind !== 'config_derived') return null;
  return value;
}

export function providerLabel(provider: string): string {
  if (provider === 'modelscope') return 'ModelScope';
  if (provider === 'huggingface') return 'Hugging Face';
  return provider;
}
