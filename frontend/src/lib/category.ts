export interface CategoryMeta {
  label: string;
  color: string;
}

export const CATEGORY_META: Record<string, CategoryMeta> = {
  attention: { label: 'ATTENTION', color: '#a78bff' },
  ffn: { label: 'FFN', color: '#6dcaff' },
  block: { label: 'BLOCK', color: '#45a8ff' },
  linear: { label: 'LINEAR', color: '#57b5ff' },
  normalization: { label: 'NORM', color: '#35d5b3' },
  activation: { label: 'ACTIVATION', color: '#ffbf5c' },
  embedding: { label: 'EMBEDDING', color: '#f38bb9' },
  shape: { label: 'SHAPE', color: '#9bb8ff' },
  elementwise: { label: 'ELEMENTWISE', color: '#f79c72' },
  reduction: { label: 'REDUCTION', color: '#53d3e2' },
  constant: { label: 'CONSTANT', color: '#6c87a8' },
  control: { label: 'CONTROL', color: '#ff6e8a' },
  input: { label: 'INPUT', color: '#38c8ff' },
  output: { label: 'OUTPUT', color: '#33d8a2' },
  other: { label: 'OTHER', color: '#8aa2c2' },
};

export function categoryMeta(category: string): CategoryMeta {
  return CATEGORY_META[category] ?? CATEGORY_META.other;
}
