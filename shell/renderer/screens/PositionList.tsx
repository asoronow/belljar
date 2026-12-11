import { useEffect, useRef, type ReactElement } from "react";

import { RowDivider } from "../components/RowDivider.js";
import { StatusMark } from "../components/StatusMark.js";
import { positionMark, regionTag, type Positions } from "../positions-model.mjs";
import type { Masks } from "../stores/mask-store.mjs";
import "./ImageList.css";

/** The props of {@link PositionList}. */
export interface PositionListProps {
  readonly saved: Positions;
  readonly now: Positions;
  /**
   * The saved masks the store has read. A section that has a mask is tagged:
   * by its mask when that is read, by its position otherwise.
   */
  readonly masks: Masks;
  /** The index of the section shown. */
  readonly selected: number;
  /** Called with the index of the section that is chosen. */
  onSelect(index: number): void;
}

/**
 * The sections under review in one row that scrolls sideways, each with its
 * mark, under a bar that is dragged to give the row more or less height.
 *
 * @remarks The height the row is dragged to is remembered from one visit to
 * the next.
 */
export function PositionList({ saved, now, masks, selected, onSelect }: PositionListProps): ReactElement {
  const row = useRef<HTMLOListElement>(null);
  const current = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    current.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [selected, now.sections.length]);

  return (
    <>
      <RowDivider name="positions" row={row} />
      <ol className="position-list" aria-label="Sections" ref={row}>
        {now.sections.map((position, index) => {
          const tag = regionTag(position.region);
          const strokes = masks[position.section];
          const masked = strokes === undefined ? position.masked : strokes.length > 0;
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
                {masked ? <span className="region-tag">MASK</span> : null}
              </button>
            </li>
          );
        })}
      </ol>
    </>
  );
}
