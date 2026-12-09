import type { IconName } from "./setup-model.mjs";

export type Child = Node | string | null;
export type Attributes = Readonly<Record<string, string>>;

const SVG = "http://www.w3.org/2000/svg";

/** Outlines on a 16 by 16 grid; each entry is one stroke. */
const ICON_PATHS: Readonly<Record<IconName, readonly string[]>> = {
  check: ["M3 8.5l3.2 3.2L13 5"],
  cross: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M6 6l4 4", "M10 6l-4 4"],
  alert: ["M8 2.5l6 10.5H2z", "M8 6.5v3", "M8 11.2v.3"],
  busy: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M8 5v3.2l2 1.3"],
  lock: ["M4.5 7.5h7v5.5h-7z", "M6 7.5V5.5a2 2 0 014 0v2"],
  plus: ["M8 3v10", "M3 8h10"],
  ring: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z"],
  half: ["M8 2.5a5.5 5.5 0 100 11 5.5 5.5 0 000-11z", "M8 2.5v11", "M10.5 3.6v8.8", "M12.6 5.4v5.2"],
};

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attributes: Attributes = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  element.append(...children.filter((child) => child !== null));
  return element;
}

/** A decorative icon: the word beside it carries the meaning. */
export function icon(name: IconName, size = 14): SVGSVGElement {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("class", "icon");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("viewBox", "0 0 16 16");
  for (const d of ICON_PATHS[name]) {
    const path = document.createElementNS(SVG, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}
