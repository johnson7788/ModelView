export function BrandMark({ size = 32 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 44 44"
      fill="none"
      aria-hidden="true"
      className="brand-mark"
    >
      <defs>
        <linearGradient id="nv-brand-grad" x1="7" y1="4" x2="38" y2="41">
          <stop stopColor="#5ce6ff" />
          <stop offset="0.5" stopColor="#318eff" />
          <stop offset="1" stopColor="#1e57e8" />
        </linearGradient>
      </defs>
      <path
        d="M22 2.7 38.8 12.2v19.5L22 41.3 5.2 31.7V12.2L22 2.7Z"
        fill="rgba(33, 121, 255, 0.11)"
        stroke="url(#nv-brand-grad)"
        strokeWidth="2.3"
        strokeLinejoin="round"
      />
      <path
        d="m13.4 26.3 8.6-14.6 8.6 14.6"
        stroke="#6be2ff"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="22" cy="26.2" r="2.8" fill="#79e7ff" />
      <circle cx="13.4" cy="18" r="1.8" fill="#45b9ff" />
      <circle cx="30.6" cy="18" r="1.8" fill="#45b9ff" />
    </svg>
  );
}
