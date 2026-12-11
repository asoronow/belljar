import { useEffect, useRef, useState, type ReactElement } from "react";

import { StatusMark } from "../components/StatusMark.js";
import { positionMark, regionTag, type Positions } from "../positions-model.mjs";
import "./ImageList.css";

const HEIGHT_KEY = "belljar.row-height.positions";

function rememberedHeight(): number | null {
  try {
    const held = Number(window.localStorage.getItem(HEIGHT_KEY));
    return Number.isFinite(held) && held > 0 ? held : null;
  } catch {
    return null;
  }
}

/** The props of {@link PositionList}. */
export interface PositionListProps {
  readonly saved: Positions;
  readonly now: Positions;
  /** The index of the section shown. */
  readonly selected: number;
  onSelect(index: number): void;
}

/**
 * The sections under review in one row that scrolls sideways, each with its
 * mark, under a bar that is dragged to give the row more or less height.
 *
 * @remarks The row takes the height it is dragged to within the least and
 * the most its style allows, and what is above it takes the rest. The height
 * is remembered from one visit to the next.
 */
export function PositionList({ saved, now, selected, onSelect }: PositionListProps): ReactElement {
  const row = useRef<HTMLOListElement>(null);
  const current = useRef<HTMLButtonElement>(null);
  const from = useRef<{ readonly y: number; readonly height: number } | null>(null);
  const [height, setHeight] = useState(rememberedHeight);

  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [selected, now.sections.length]);

  return (
    <>
      <div
        className="position-divider"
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
          if (from.current !== null) {
            setHeight(from.current.height + from.current.y - event.clientY);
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
          setHeight(taken);
          try {
            window.localStorage.setItem(HEIGHT_KEY, String(taken));
          } catch {
            // The height is kept for this visit only.
          }
        }}
      />
      <ol className="position-list" aria-label="Sections" ref={row} style={height === null ? undefined : { height }}>
        {now.sections.map((position, index) => {
          const tag = regionTag(position.region);
          return (
            <li key={position.section}>
              <button
                type="button"
                className="position-row"
                aria-current={index === selected ? "true" : undefined}
                ref={index === selected ? current : undefined}
                onClick={() => {
                  onSelect(index);
                }}
              >
                <StatusMark mark={positionMark(saved, now, index)} variant="bare" />
                <span className="position-row__name">{position.section}</span>
                {tag === null ? null : <span className="region-tag">{tag}</span>}
              </button>
            </li>
          );
        })}
      </ol>
    </>
  );
}
