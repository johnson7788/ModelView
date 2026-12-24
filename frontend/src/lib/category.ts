export interface CategoryMeta {
  label: string;
  color: string;
}

export const CATEGORY_META: Record<string, CategoryMeta> = {
  attention: { label: 'ATTENTION', color: '#ff9678' },
  ffn: { label: 'FFN', color: '#d7ea7e' },
  block: { label: 'BLOCK', color: '#c9dcb0' },
  linear: { label: 'LINEAR', color: '#7bb8ff' },
  normalization: { label: 'NORM', color: '#65d7ba' },
  activation: { label: 'ACTIVATION', color: '#f4c85f' },
  embedding: { label: 'EMBEDDING', color: '#eaa0bc' },
  shape: { label: 'SHAPE', color: '#9eb2c7' },
  elementwise: { label: 'ELEMENTWISE', color: '#aaa5f4' },
  reduction: { label: 'REDUCTION', color: '#75c6c0' },
  constant: { label: 'CONSTANT', color: '#8f9c94' },
  control: { label: 'CONTROL', color: '#ef6b6b' },
  input: { label: 'INPUT', color: '#d4f36a' },
  output: { label: 'OUTPUT', color: '#ffb166' },
  other: { label: 'OTHER', color: '#9aa99e' },
};

export function categoryMeta(category: string): CategoryMeta {
  return CATEGORY_META[category] ?? CATEGORY_META.other;
}
