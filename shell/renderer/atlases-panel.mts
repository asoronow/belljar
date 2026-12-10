import { AGE_RANGES, AGE_RANGE_LABELS, type AgeRange, type AtlasRow, type RowAction } from "./atlases-model.mjs";
import { panel, statusMark } from "./components.mjs";
import { el } from "./dom.mjs";

export interface AtlasesPanel {
  readonly element: HTMLElement;
  /** Show the rows as they stand; returns whether the focus was on something that is gone now. */
  render(rows: readonly AtlasRow[]): boolean;
}

interface RowParts {
  readonly markSlot: HTMLElement;
  readonly bar: HTMLProgressElement;
  readonly button: HTMLButtonElement;
  readonly buttonLabel: HTMLElement;
  shown: string;
  action: RowAction | null;
}

/**
 * The atlases of the age ranges, one row each. The rows are made once and
 * changed in place, so that a button keeps the focus while the download of
 * its row goes on.
 */
export function createAtlasesPanel(onAction: (range: AgeRange, action: RowAction) => void): AtlasesPanel {
  const parts = new Map<AgeRange, RowParts>();
  const list = el("ul", { class: "atlas-list" });
  for (const range of AGE_RANGES) {
    const markSlot = el("span", { class: "atlas-row__mark" });
    const bar = el("progress", { class: "atlas-row__bar", max: "1", hidden: "", "aria-label": `${AGE_RANGE_LABELS[range]} download` });
    const buttonLabel = el("span", {});
    const button = el("button", { type: "button", class: "button button--quiet button--small", hidden: "" }, buttonLabel);
    const row: RowParts = { markSlot, bar, button, buttonLabel, shown: "", action: null };
    button.addEventListener("click", () => {
      if (row.action !== null) {
        onAction(range, row.action);
      }
    });
    parts.set(range, row);
    list.append(el("li", { class: "atlas-row" }, markSlot, el("span", { class: "atlas-row__name" }, AGE_RANGE_LABELS[range]), bar, button));
  }
  const element = panel({ heading: "ATLASES", headingId: "setup-atlases" }, list);

  return {
    element,
    render(rows) {
      let focusLost = false;
      for (const row of rows) {
        const made = parts.get(row.range);
        if (made === undefined) {
          continue;
        }
        const mark = `${row.mark.tone}:${row.mark.icon}:${row.mark.word}`;
        if (made.shown !== mark) {
          made.shown = mark;
          made.markSlot.replaceChildren(statusMark(row.mark));
        }
        const progress = row.progress;
        made.bar.hidden = progress === undefined;
        if (progress === undefined || progress === null) {
          made.bar.removeAttribute("value");
        } else {
          made.bar.value = progress;
        }
        made.action = row.action?.kind ?? null;
        if (row.action === null) {
          focusLost ||= made.button === document.activeElement;
          made.button.hidden = true;
        } else {
          made.button.hidden = false;
          if (made.buttonLabel.textContent !== row.action.label) {
            made.buttonLabel.textContent = row.action.label;
          }
          made.button.setAttribute("aria-label", row.action.name);
        }
      }
      return focusLost;
    },
  };
}
