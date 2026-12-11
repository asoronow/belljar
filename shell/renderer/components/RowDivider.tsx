import { useLayoutEffect, useRef, type ReactElement, type RefObject } from "react";

import "./RowDivider.css";

function remembered(key: string): number | null {
  try {
    const held = Number(window.localStorage.getItem(key));
    return Number.isFinite(held) && held > 0 ? held : null;
  } catch {
    return null;
  }
}

/** The props of {@link RowDivider}. */
export interface RowDividerProps {
  /** What the height of the row is remembered under. */
  readonly name: string;
  /** The row under the bar, whose height the bar sets. */
  readonly row: RefObject<HTMLElement | null>;
}

/**
 * A bar to drag between a viewer and the row of sections under it: the row
 * takes the height it is dragged to, within the least and the most its style
 * allows, and the viewer what is left. The height is remembered.
 */
export function RowDivider({ name, row }: RowDividerProps): ReactElement {
  const key = `belljar.row-height.${name}`;
  const from = useRef<{ readonly y: number; readonly height: number } | null>(null);

  useLayoutEffect(() => {
    const held = remembered(key);
    if (held !== null && row.current !== null) {
      row.current.style.height = `${String(held)}px`;
    }
  }, [key, row]);

  return (
    <div
      className="row-divider"
      role="separator"
      aria-orientation="horizontal"
      aria-label="Resize the sections"
      onPointerDown={(event) => {
        if (row.current !== null) {
          from.current = { y: event.clientY, height: row.current.offsetHeight };
          event.currentTarget.setPointerCapture(event.pointerId);
          event.preventDefault();
        }
      }}
      onPointerMove={(event) => {
        if (from.current !== null && row.current !== null) {
          row.current.style.height = `${String(from.current.height + from.current.y - event.clientY)}px`;
        }
      }}
      onPointerUp={(event) => {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }}
      // Fired however the drag ends: the button let go, the pointer taken away, the window left.
      onLostPointerCapture={() => {
        if (from.current === null || row.current === null) {
          return;
        }
        from.current = null;
        // What the style let the row take, which is what a next visit can be given again.
        const taken = row.current.offsetHeight;
        row.current.style.height = `${String(taken)}px`;
        try {
          window.localStorage.setItem(key, String(taken));
        } catch {
          // The height is kept for this visit only.
        }
      }}
    />
  );
}
