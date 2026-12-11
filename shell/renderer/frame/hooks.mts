import { useEffect, useState, useSyncExternalStore } from "react";

function onHashChange(listener: () => void): () => void {
  window.addEventListener("hashchange", listener);
  return () => {
    window.removeEventListener("hashchange", listener);
  };
}

/** The hash the window is at; the component is drawn again when it changes. */
export function useHash(): string {
  return useSyncExternalStore(onHashChange, () => window.location.hash);
}

/**
 * The time in milliseconds, told again each second while `ticking`: what
 * shows how long something has run draws itself again by it.
 */
export function useNow(ticking: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!ticking) {
      return undefined;
    }
    setNow(Date.now());
    const timer = setInterval(() => {
      setNow(Date.now());
    }, 1_000);
    return () => {
      clearInterval(timer);
    };
  }, [ticking]);
  return now;
}
