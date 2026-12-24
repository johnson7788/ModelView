export function BrandMark({ size = 30 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 38 38"
      fill="none"
      aria-hidden="true"
      className="brand-mark"
    >
      <rect x="1" y="1" width="36" height="36" rx="9" stroke="currentColor" strokeOpacity="0.35" />
      <path
        d="M9.5 25.5V12l9.5 9.5L28.5 12v13.5"
        stroke="currentColor"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="19" cy="21.7" r="2.7" fill="var(--accent)" />
    </svg>
  );
}
