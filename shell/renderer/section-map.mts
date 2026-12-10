import { el } from "./dom.mjs";
import {
  SECTION_STATE_WORDS,
  cellText,
  mapDensity,
  mapSummary,
  movedCell,
  sectionHash,
  type SectionEntry,
  type SectionState,
} from "./section-model.mjs";

export interface SectionMap {
  readonly element: HTMLElement;
  /** Show the sections of the project of a folder, each as one cell that leads to it. */
  setSections(folder: string, sections: readonly SectionEntry[]): void;
  /** Draw the cell of one section as the one a step is at, until the sections are set again. */
  markRunning(stem: string): void;
}

const LEGEND: readonly SectionState[] = ["done", "partial", "failed", "empty"];

/**
 * The sections of a project as a map of small cells, one for each, drawn by
 * its state. The map is one stop of the Tab key: the arrow keys move among
 * its cells. A project can have thousands of sections, so a cell carries no
 * listener of its own; the map listens for all of them.
 */
export function createSectionMap(): SectionMap {
  let shown: readonly SectionEntry[] = [];
  let cells: HTMLAnchorElement[] = [];
  /** The cell the Tab key stops at. */
  let stop = 0;

  const grid = el("div", { class: "cell-map__cells", role: "group" });
  const readout = el("p", { class: "cell-map__name", "aria-hidden": "true" });
  const legend = el(
    "ul",
    { class: "cell-map__legend", "aria-hidden": "true" },
    ...LEGEND.map((state) =>
      el("li", {}, el("span", { class: "cell-map__cell", "data-state": state }), SECTION_STATE_WORDS[state].toUpperCase()),
    ),
  );
  const element = el("div", { class: "cell-map" }, el("div", { class: "cell-map__head" }, readout, legend), grid);

  function indexOf(target: EventTarget | null): number | null {
    const cell = target instanceof Element ? target.closest<HTMLElement>(".cell-map__cell") : null;
    const index = cell === null ? Number.NaN : Number(cell.dataset["index"]);
    return Number.isInteger(index) && index >= 0 && index < cells.length ? index : null;
  }

  function tell(index: number | null): void {
    const section = index === null ? undefined : shown[index];
    readout.textContent = section === undefined ? "" : cellText(section);
  }

  function columns(): number {
    return getComputedStyle(grid).gridTemplateColumns.split(" ").filter((track) => track !== "").length;
  }

  function moveStop(index: number): void {
    cells[stop]?.setAttribute("tabindex", "-1");
    stop = index;
    cells[stop]?.setAttribute("tabindex", "0");
  }

  grid.addEventListener("keydown", (event) => {
    const from = indexOf(event.target);
    if (from === null || event.ctrlKey || event.metaKey || event.altKey) {
      return;
    }
    const to = movedCell(from, event.key, cells.length, columns());
    if (to === null) {
      return;
    }
    event.preventDefault();
    moveStop(to);
    cells[to]?.focus();
  });
  grid.addEventListener("focusin", (event) => {
    const index = indexOf(event.target);
    if (index !== null) {
      moveStop(index);
    }
    tell(index);
  });
  grid.addEventListener("focusout", () => {
    tell(null);
  });
  grid.addEventListener("pointerover", (event) => {
    tell(indexOf(event.target));
  });
  grid.addEventListener("pointerleave", () => {
    tell(grid.contains(document.activeElement) ? indexOf(document.activeElement) : null);
  });

  return {
    element,
    setSections(folder, sections) {
      shown = sections;
      stop = 0;
      cells = sections.map((section, index) =>
        el("a", {
          class: "cell-map__cell",
          href: sectionHash(folder, section.stem),
          "data-state": section.state,
          "data-index": String(index),
          tabindex: index === 0 ? "0" : "-1",
          "aria-label": `${section.stem}, ${SECTION_STATE_WORDS[section.state]}`,
        }),
      );
      grid.dataset["density"] = mapDensity(sections.length);
      grid.setAttribute("aria-label", mapSummary(sections));
      // Handed over as one fragment: thousands of cells are laid out once.
      const fragment = document.createDocumentFragment();
      for (const cell of cells) {
        fragment.appendChild(cell);
      }
      grid.replaceChildren(fragment);
      tell(null);
    },
    markRunning(stem) {
      // A step goes through the sections in their order, so the one before is behind it.
      grid.querySelector('[data-state="running"]')?.setAttribute("data-state", "partial");
      cells[shown.findIndex((section) => section.stem === stem)]?.setAttribute("data-state", "running");
    },
  };
}
