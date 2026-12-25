import { ChevronDown } from 'lucide-react';
import type { ReactNode } from 'react';

interface LibrarySectionProps {
  id: string;
  kicker: string;
  title: string;
  description?: string;
  open: boolean;
  onToggle: () => void;
  meta?: ReactNode;
  children: ReactNode;
  className?: string;
}

/**
 * Full-width, collapsible block used by the model library.
 * Its body stays mounted while hidden so upload drafts and example state survive a collapse.
 */
export function LibrarySection({
  id,
  kicker,
  title,
  description,
  open,
  onToggle,
  meta,
  children,
  className = '',
}: LibrarySectionProps) {
  return (
    <section
      className={`nv-panel nv-library-section${open ? ' is-open' : ''} ${className}`.trim()}
      aria-labelledby={`${id}-title`}
      data-library-section={id}
    >
      <header className="nv-library-section__head">
        <div className="nv-library-section__copy">
          <span className="nv-kicker">
            <i />
            {kicker}
          </span>
          <h2 id={`${id}-title`}>{title}</h2>
          {description && <p>{description}</p>}
        </div>
        <div className="nv-library-section__controls">
          {meta}
          <button
            type="button"
            className="nv-library-section__toggle"
            aria-expanded={open}
            aria-controls={`${id}-body`}
            aria-label={`${open ? '收起' : '展开'} ${title}`}
            onClick={onToggle}
          >
            {open ? '收起' : '展开'}
            <ChevronDown size={14} strokeWidth={2.2} />
          </button>
        </div>
      </header>
      <div id={`${id}-body`} className="nv-library-section__body" hidden={!open}>
        {children}
      </div>
    </section>
  );
}
