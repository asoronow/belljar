import { el } from "./dom.mjs";

function remembered(key: string): number | null {
  try {
    const held = Number(window.localStorage.getItem(key));
    return Number.isFinite(held) && held > 0 ? held : null;
  } catch {
    return null;
  }
}

/**
 * A bar to drag between a viewer and the row of sections under it: the row
 * takes the height it is dragged to, within the least and the most its style
 * allows, and the viewer what is left. The height is remembered under `name`.
 */
export function createRowDivider(name: string, row: HTMLElement): HTMLElement {
  const key = `belljar.row-height.${name}`;
  const divider = el("div", { class: "row-divider", role: "separator", "aria-orientation": "horizontal", "aria-label": "Resize the sections" });
  const held = remembered(key);
  if (held !== null) {
    row.style.height = `${String(held)}px`;
  }
  let from: { readonly y: number; readonly height: number } | null = null;

  divider.addEventListener("pointerdown", (event) => {
    from = { y: event.clientY, height: row.offsetHeight };
    divider.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  divider.addEventListener("pointermove", (event) => {
    if (from !== null) {
      row.style.height = `${String(from.height + from.y - event.clientY)}px`;
    }
  });
  const dropped = (): void => {
    if (from === null) {
      return;
    }
    from = null;
    // What the style let the row take, which is what a next visit can be given again.
    const taken = row.offsetHeight;
    row.style.height = `${String(taken)}px`;
    try {
      window.localStorage.setItem(key, String(taken));
    } catch {
      // The height is kept for this visit only.
    }
  };
  divider.addEventListener("pointerup", (event) => {
    divider.releasePointerCapture(event.pointerId);
  });
  // Fired however the drag ends: the button let go, the pointer taken away, the window left.
  divider.addEventListener("lostpointercapture", dropped);
  return divider;
}
