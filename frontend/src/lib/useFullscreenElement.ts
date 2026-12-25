import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';

type WebkitDocument = Document & {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
};

type WebkitElement = HTMLElement & {
  webkitRequestFullscreen?: () => Promise<void> | void;
};

function fullscreenElement(): Element | null {
  const doc = document as WebkitDocument;
  return document.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
}

async function leaveBrowserFullscreen(): Promise<void> {
  try {
    if (typeof document.exitFullscreen === 'function') {
      await document.exitFullscreen();
    } else {
      const webkitExit = (document as WebkitDocument).webkitExitFullscreen;
      if (webkitExit) await Promise.resolve(webkitExit.call(document));
    }
  } catch {
    // The CSS fallback state is still cleared by the caller.
  }
}

export interface FullscreenElement<T extends HTMLElement> {
  ref: RefObject<T | null>;
  isFullscreen: boolean;
  toggleFullscreen: () => Promise<void>;
}

/**
 * Toggle one element into browser fullscreen with a CSS viewport fallback.
 *
 * The browser request can be rejected (permissions policy, embedded webview,
 * or a browser that lacks the API). In that case `isFullscreen` still flips
 * and the caller adds the `.is-fullscreen` viewport layer; Escape and toggle
 * both exit.
 */
export function useFullscreenElement<T extends HTMLElement>(): FullscreenElement<T> {
  const ref = useRef<T | null>(null);
  const [nativeFullscreen, setNativeFullscreen] = useState(false);
  const [pseudoFullscreen, setPseudoFullscreen] = useState(false);
  const isFullscreen = nativeFullscreen || pseudoFullscreen;

  useEffect(() => {
    const sync = () => {
      const active = ref.current !== null && fullscreenElement() === ref.current;
      setNativeFullscreen(active);
      if (active) setPseudoFullscreen(false);
    };
    document.addEventListener('fullscreenchange', sync);
    document.addEventListener('webkitfullscreenchange', sync);
    sync();
    return () => {
      document.removeEventListener('fullscreenchange', sync);
      document.removeEventListener('webkitfullscreenchange', sync);
    };
  }, []);

  useEffect(() => {
    if (!pseudoFullscreen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      setPseudoFullscreen(false);
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = previousOverflow;
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [pseudoFullscreen]);

  useEffect(() => {
    if (!nativeFullscreen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      void leaveBrowserFullscreen();
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [nativeFullscreen]);

  const toggleFullscreen = useCallback(async () => {
    const element = ref.current;
    if (!element) return;

    if (isFullscreen) {
      if (fullscreenElement() === element) {
        await leaveBrowserFullscreen();
      }
      setPseudoFullscreen(false);
      return;
    }

    try {
      if (typeof element.requestFullscreen === 'function') {
        await element.requestFullscreen();
        return;
      }
      const webkitRequest = (element as WebkitElement).webkitRequestFullscreen;
      if (webkitRequest) {
        await Promise.resolve(webkitRequest.call(element));
        return;
      }
    } catch {
      // Use the in-page viewport fallback when the browser refuses.
    }
    setPseudoFullscreen(true);
  }, [isFullscreen]);

  return { ref, isFullscreen, toggleFullscreen };
}
