import { regionTagOf } from "./components.mjs";
import { el } from "./dom.mjs";
import { IMAGE_MARKS, SECTION_STATE_WORDS, type ImageTold, type SectionEntry } from "./section-model.mjs";

export interface ImageListOptions {
  /** Whether the detection image of each section is shown beside its alignment image. */
  readonly detection: boolean;
  /** Where the row of a section leads; a list of sections that are not made yet leads nowhere and tells no state. */
  readonly href?: (stem: string) => string;
}

export interface ImageList {
  readonly element: HTMLElement;
  /** Show the sections in their order. The same sections shown again keep their rows, so the list stays where it was scrolled to. */
  show(sections: readonly SectionEntry[], options: ImageListOptions): void;
}

function image(mark: string, told: ImageTold | null): HTMLElement {
  return el(
    "span",
    { class: "image-list__image", ...(told === null ? { "data-empty": "" } : {}) },
    el("span", { class: "image-list__mark" }, mark),
    el("span", { class: "image-list__name" }, told === null ? IMAGE_MARKS.none : told.name),
    el("span", { class: "image-list__size" }, [told?.size, told?.notes].filter((part) => part !== undefined && part !== "").join(" · ")),
    told == null || told.refused === null ? null : el("span", { class: "image-list__refused" }, told.refused === "" ? "✕ REFUSED" : `✕ REFUSED · ${told.refused}`),
    told == null || told.large === null ? null : el("span", { class: "image-list__large" }, told.large === "" ? "⚠ LARGE" : `⚠ LARGE · ${told.large}`),
  );
}

/**
 * The sections of a project, one row each, with the images each has: the one
 * it is aligned by and the one its cells are detected in, by the name and the
 * size of the file. The list scrolls inside itself.
 */
export function createImageList(): ImageList {
  const element = el("ol", { class: "image-list", "aria-label": "Images of the sections" });
  let stems = "";
  let rows: { readonly state: HTMLElement; readonly failure: HTMLElement }[] = [];

  return {
    element,
    show(sections, options) {
      const key = JSON.stringify([sections.map((section) => [section.stem, section.region, section.alignment, section.detection]), options.detection, options.href !== undefined]);
      if (key !== stems) {
        stems = key;
        rows = sections.map(() => ({
          state: el("span", { class: "cell-map__cell" }),
          failure: el("span", { class: "image-list__failure" }),
        }));
        element.replaceChildren(
          ...sections.map((section, index) => {
            const row = rows[index];
            const parts = [
              options.href === undefined ? null : (row?.state ?? null),
              el("span", { class: "image-list__stem" }, section.stem, regionTagOf(section.region)),
              image(IMAGE_MARKS.alignment, section.alignment),
              options.detection ? image(IMAGE_MARKS.detection, section.detection) : null,
              options.href === undefined ? null : (row?.failure ?? null),
            ];
            return el(
              "li",
              {},
              options.href === undefined
                ? el("div", { class: "image-list__row" }, ...parts)
                : el("a", { class: "image-list__row", href: options.href(section.stem) }, ...parts),
            );
          }),
        );
      }
      sections.forEach((section, index) => {
        const row = rows[index];
        if (row !== undefined) {
          row.state.dataset["state"] = section.state;
          row.state.title = SECTION_STATE_WORDS[section.state];
          row.failure.textContent = section.failure ?? "";
        }
      });
    },
  };
}
