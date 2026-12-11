import { memo, useRef, useState, type KeyboardEvent, type ReactElement } from "react";

import {
  SECTION_STATE_WORDS,
  cellText,
  mapDensity,
  mapSummary,
  movedCell,
  sectionHash,
  type SectionEntry,
  type SectionState,
} from "../section-model.mjs";
import "./SectionMap.css";

const LEGEND: readonly SectionState[] = ["done", "running", "review", "flagged", "failed", "partial", "empty"];

/** The props of {@link SectionMap}. */
export interface SectionMapProps {
  readonly folder: string;
  readonly sections: readonly SectionEntry[];
}

function indexOf(target: EventTarget | null, count: number): number | null {
  const cell = target instanceof Element ? target.closest<HTMLElement>(".cell-map__cell") : null;
  const index = cell === null ? Number.NaN : Number(cell.dataset["index"]);
  return Number.isInteger(index) && index >= 0 && index < count ? index : null;
}

/**
 * The sections of a project as a map of small cells, one for each, drawn by
 * its state and leading to it.
 *
 * @remarks The map is one stop of the Tab key: the arrow keys move among its
 * cells. A project can have thousands of sections, so a cell carries no
 * listener of its own; the map listens for all of them.
 */
export const SectionMap = memo(function SectionMap({ folder, sections }: SectionMapProps): ReactElement {
  const grid = useRef<HTMLDivElement>(null);
  /** The cell the Tab key stops at. */
  const [stop, setStop] = useState(0);
  const [told, setTold] = useState<number | null>(null);
  const section = told === null ? undefined : sections[told];

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    const from = indexOf(event.target, sections.length);
    const element = grid.current;
    if (from === null || element === null || event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }
    const columns = getComputedStyle(element).gridTemplateColumns.split(" ").filter((track) => track !== "").length;
    const to = movedCell(from, event.key, sections.length, columns);
    if (to === null) {
      return;
    }
    event.preventDefault();
    setStop(to);
    element.querySelector<HTMLElement>(`[data-index="${String(to)}"]`)?.focus();
  }

  return (
    <div className="cell-map">
      <div className="cell-map__head">
        <p className="cell-map__name" aria-hidden="true">
          {section === undefined ? "" : cellText(section)}
        </p>
        <ul className="cell-map__legend" aria-hidden="true">
          {LEGEND.map((state) => (
            <li key={state}>
              <span className="cell-map__cell" data-state={state} />
              {SECTION_STATE_WORDS[state].toUpperCase()}
            </li>
          ))}
        </ul>
      </div>
      <div
        className="cell-map__cells"
        role="group"
        ref={grid}
        data-density={mapDensity(sections.length)}
        aria-label={mapSummary(sections)}
        onKeyDown={onKeyDown}
        onFocus={(event) => {
          const index = indexOf(event.target, sections.length);
          if (index !== null) {
            setStop(index);
          }
          setTold(index);
        }}
        onBlur={() => {
          setTold(null);
        }}
        onPointerOver={(event) => {
          setTold(indexOf(event.target, sections.length));
        }}
        onPointerLeave={() => {
          setTold(grid.current?.contains(document.activeElement) === true ? indexOf(document.activeElement, sections.length) : null);
        }}
      >
        {sections.map((entry, index) => (
          <a
            key={entry.stem}
            className="cell-map__cell"
            href={sectionHash(folder, entry.stem)}
            data-state={entry.state}
            data-index={index}
            tabIndex={index === Math.min(stop, sections.length - 1) ? 0 : -1}
            aria-label={`${entry.stem}, ${SECTION_STATE_WORDS[entry.state]}`}
          />
        ))}
      </div>
    </div>
  );
});
