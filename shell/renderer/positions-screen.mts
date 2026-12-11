import type { ShellApi } from "../api.mjs";
import { actionBanner, button, choiceGroup, keyLegend, noteBanner, regionTagOf, statusMark, wayBack } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { isRecord } from "./json.mjs";
import {
  acceptParams,
  acceptedText,
  allAccepted,
  angleText,
  isDirty,
  isUnaccepted,
  keyMove,
  nextUnaccepted,
  parsePositions,
  positionMark,
  REGION_CHOICES,
  sliceParams,
  withAngle,
  withAp,
  withLinked,
  withRegion,
  type Axis,
  type Positions,
  type Range,
} from "./positions-model.mjs";
import { projectHash } from "./projects-model.mjs";
import { createRowDivider } from "./row-divider.mjs";
import { isSuperseded, sectionHash, tilesAnswer } from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";
import type { TileKeeper } from "./tile-keeper.mjs";
import { defaultChannels, tilesBase } from "./viewer-model.mjs";
import { createViewer } from "./viewer.mjs";

export interface PositionsScreen extends Screen {
  /** Show the positions of the sections of the project of a folder. */
  open(folder: string): void;
}

const NOT_READ = "The positions could not be read";
const NOT_SAVED = "The positions could not be saved";
/** A drag of a slider asks for one slice when it rests, not one for each step of it. */
const SLICE_DELAY_MS = 120;
const OUTLINE = [240, 168, 58, 255];
const NOTHING = [0, 0, 0, 0];

interface NumberControl {
  readonly element: HTMLElement;
  set(value: number, range: Range): void;
}

/** A value on a slider, with a step either way and a field to type it in. */
function numberControl(label: string, step: number, show: (value: number) => string, onChange: (value: number) => void): NumberControl {
  let held = 0;
  const id = `positions-${label.toLowerCase().replaceAll(" ", "-")}`;
  const slider = el("input", { type: "range", class: "dial__slider", id, step: String(step) });
  const field = el("input", { type: "number", class: "dial__field", step: String(step), "aria-label": label });
  const shown = el("span", { class: "dial__value", "aria-hidden": "true" });
  slider.addEventListener("input", () => {
    onChange(Number(slider.value));
  });
  field.addEventListener("change", () => {
    if (field.value !== "" && Number.isFinite(Number(field.value))) {
      onChange(Number(field.value));
    } else {
      field.value = String(held);
    }
  });
  const stepBy = (by: number, name: string, sign: string): HTMLButtonElement => {
    const made = el("button", { type: "button", class: "button button--quiet dial__step", "aria-label": `${label}: ${name}` }, sign);
    made.addEventListener("click", () => {
      onChange(held + by);
    });
    return made;
  };
  return {
    element: el(
      "div",
      { class: "dial" },
      el("div", { class: "dial__head" }, el("label", { class: "dial__label", for: id }, label), shown),
      el("div", { class: "dial__row" }, stepBy(-step, "less", "−"), slider, stepBy(step, "more", "+"), field),
    ),
    set(value, [least, most]) {
      held = value;
      slider.min = String(least);
      slider.max = String(most);
      slider.value = String(value);
      shown.textContent = show(value);
      if (document.activeElement !== field) {
        field.min = String(least);
        field.max = String(most);
        field.value = String(Math.round(value * 10) / 10);
      }
    },
  };
}

async function pictureOf(base64: unknown): Promise<ImageBitmap | null> {
  if (typeof base64 !== "string") {
    return null;
  }
  try {
    const bytes = Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
    return await createImageBitmap(new Blob([bytes], { type: "image/png" }));
  } catch {
    return null;
  }
}

/**
 * The sections of a project beside the plane of the atlas each is thought to
 * be cut at, where the position along the brain and the two angles of the
 * cut are corrected and saved.
 */
export function createPositionsScreen(shell: ShellApi, keeper: TileKeeper): PositionsScreen {
  // An answer for a project or a plane asked for earlier, or after the screen was left, is not shown.
  let asked = 0;
  let sliceAsked = 0;
  let sliceTimer: ReturnType<typeof setTimeout> | null = null;
  let folder: string | null = null;
  let saved: Positions | null = null;
  let now: Positions | null = null;
  let selected = 0;
  let saving = false;
  let failure: string | null = null;
  let shownStem: string | null = null;
  let revision = 0;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Positions");
  const meta = el("p", { class: "screen__meta" });
  /** Whether the way back was tried with changes that are not saved. */
  let leaving = false;
  const unsaved = (): boolean => saved !== null && now !== null && isDirty(saved, now);
  const back = wayBack(unsaved, () => {
    leaving = true;
    renderBanner();
  });
  const previous = button({ label: "Previous", variant: "quiet", onPress: () => select(selected - 1) });
  const next = button({ label: "Next", variant: "quiet", onPress: () => select(selected + 1) });
  const accept = button({ label: "Accept", variant: "primary", onPress: () => void acceptNow(selected, true) });
  const all = button({ label: "Accept all", variant: "quiet", onPress: () => void acceptNow(null, false) });
  /** What the banner tells; it is built again only when that changes. */
  let bannerKey = "";
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const list = el("ol", { class: "position-list", "aria-label": "Sections" });
  const viewer = createViewer({ label: "Section" });
  const noTiles = el("a", { class: "position-pane__note", href: "#projects" }, "No tiles yet");
  const atlas = el("canvas", { class: "position-pane__atlas", role: "img", "aria-label": "Atlas" });
  const ap = numberControl("Front to back", 1, (value) => String(Math.round(value)), (value) => {
    edit((positions) => withAp(positions, selected, value));
  });
  const angle = (label: string, axis: Axis): NumberControl =>
    numberControl(label, 0.1, angleText, (value) => {
      edit((positions) => withAngle(positions, selected, axis, Math.round(value * 10) / 10));
    });
  const tiltY = angle("Tilt left to right", "angleY");
  const tiltX = angle("Tilt top to bottom", "angleX");
  const linked = el("input", { type: "checkbox", class: "dial__check", id: "positions-linked" });
  linked.addEventListener("change", () => {
    edit((positions) => withLinked(positions, selected, linked.checked));
  });
  const region = choiceGroup("positions-region", REGION_CHOICES, (chosen) => {
    edit((positions) => withRegion(positions, selected, chosen));
  });
  region.element.classList.add("positions__region");
  const body = el(
    "div",
    { class: "positions", hidden: "" },
    el(
      "div",
      { class: "positions__main" },
      el(
        "div",
        { class: "positions__controls" },
        ap.element,
        tiltY.element,
        tiltX.element,
        el(
          "div",
          { class: "dial dial--check" },
          linked,
          el("label", { for: "positions-linked" }, "Same angles for all sections"),
          el("span", { id: "positions-region", class: "visually-hidden" }, "Part of the brain in the section"),
          region.element,
          keyLegend([
            { keys: ["Space"], label: "Accept" },
            { keys: ["←", "→"], label: "Section" },
            { keys: ["↑", "↓"], label: "Position" },
          ]),
        ),
      ),
      el(
        "div",
        { class: "positions__panes" },
        el("div", { class: "position-pane" }, el("div", { class: "position-pane__label" }, "SECTION"), viewer.element, noTiles),
        el("div", { class: "position-pane" }, el("div", { class: "position-pane__label" }, "ATLAS"), atlas),
      ),
    ),
    createRowDivider("positions", list),
    list,
  );
  const element = el(
    "div",
    { class: "screen screen--stage" },
    el("div", { class: "screen__top" }, back, el("div", { class: "screen__title" }, heading, meta), previous, next, all, accept),
    bannerSlot,
    body,
  );

  function renderBanner(): void {
    const dirty = unsaved();
    leaving &&= dirty;
    const done = !dirty && now !== null && allAccepted(now);
    const key = failure ?? (dirty ? (leaving ? "leaving" : "unsaved") : done ? "done" : "");
    if (key === bannerKey) {
      return;
    }
    bannerKey = key;
    if (failure !== null) {
      bannerSlot.replaceChildren(noteBanner("fail", failure));
    } else if (dirty) {
      const of = folder;
      bannerSlot.replaceChildren(
        leaving && of !== null
          ? actionBanner({
              tone: "warn",
              text: "Unsaved changes",
              action: {
                label: "Leave without saving",
                variant: "quiet",
                onPress: () => {
                  window.location.hash = projectHash(of);
                },
              },
            })
          : noteBanner("warn", "Unsaved changes"),
      );
    } else if (done) {
      const of = folder;
      bannerSlot.replaceChildren(
        actionBanner({
          tone: "good",
          text: "All positions accepted",
          action: {
            label: "Back to project",
            variant: "primary",
            onPress: () => {
              if (of !== null) {
                window.location.hash = projectHash(of);
              }
            },
          },
        }),
      );
    } else {
      bannerSlot.replaceChildren();
    }
  }

  function render(): void {
    renderBanner();
    if (saved === null || now === null) {
      body.hidden = true;
      accept.disabled = true;
      all.disabled = true;
      previous.disabled = true;
      next.disabled = true;
      return;
    }
    const position = now.sections[selected];
    if (position === undefined) {
      return;
    }
    const held = saved;
    const positions = now;
    body.hidden = false;
    meta.textContent = `${position.section} · ${String(selected + 1)}/${String(positions.sections.length)} · ${acceptedText(held)}`;
    accept.disabled = saving || !isUnaccepted(held, positions, selected);
    all.disabled = saving || !positions.sections.some((_row, index) => isUnaccepted(held, positions, index));
    previous.disabled = selected === 0;
    next.disabled = selected === positions.sections.length - 1;
    list.replaceChildren(
      ...positions.sections.map((row, index) => {
        const item = el(
          "button",
          { type: "button", class: "position-row", ...(index === selected ? { "aria-current": "true" } : {}) },
          statusMark(positionMark(held, positions, index), "bare"),
          el("span", { class: "position-row__name" }, row.section),
          regionTagOf(row.region),
        );
        item.addEventListener("click", () => {
          select(index);
        });
        return el("li", {}, item);
      }),
    );
    list.querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
    ap.set(position.ap, positions.apRange);
    tiltY.set(position.angleY, positions.angleRange);
    tiltX.set(position.angleX, positions.angleRange);
    linked.checked = position.linked;
    region.select(position.region);
  }

  function drawAtlas(reference: ImageBitmap, outlines: ImageBitmap | null): void {
    atlas.width = reference.width;
    atlas.height = reference.height;
    const context = atlas.getContext("2d");
    if (context === null) {
      return;
    }
    context.drawImage(reference, 0, 0);
    if (outlines !== null) {
      // Only the pixels that are set are drawn, in one colour: the rest of the image is black or nothing.
      const layer = new OffscreenCanvas(outlines.width, outlines.height);
      const drawn = layer.getContext("2d");
      if (drawn !== null) {
        drawn.drawImage(outlines, 0, 0);
        const image = drawn.getImageData(0, 0, layer.width, layer.height);
        const pixels = image.data;
        for (let at = 0; at < pixels.length; at += 4) {
          const set = (pixels[at] ?? 0) > 127 && (pixels[at + 3] ?? 0) > 127;
          pixels.set(set ? OUTLINE : NOTHING, at);
        }
        drawn.putImageData(image, 0, 0);
        context.drawImage(layer, 0, 0);
      }
    }
  }

  async function askSlice(): Promise<void> {
    const position = now?.sections[selected];
    if (position === undefined) {
      return;
    }
    const asking = ++sliceAsked;
    const outcome = await shell.invoke("view.atlas_slice", sliceParams(position));
    // One asked for since takes the place of this one at the server too, which then answers this as superseded.
    if (asking !== sliceAsked || isSuperseded(outcome)) {
      return;
    }
    if (!outcome.ok || !isRecord(outcome.result)) {
      failure = outcome.ok ? "The atlas cannot be shown" : failureSentence(outcome.error, "The atlas cannot be shown");
      renderBanner();
      return;
    }
    const [reference, outlines] = await Promise.all([pictureOf(outcome.result["reference_png"]), pictureOf(outcome.result["outlines_png"])]);
    if (asking === sliceAsked && reference !== null) {
      drawAtlas(reference, outlines);
    }
  }

  function slice(delayMs: number): void {
    if (sliceTimer !== null) {
      clearTimeout(sliceTimer);
    }
    sliceTimer = setTimeout(() => {
      sliceTimer = null;
      void askSlice();
    }, delayMs);
  }

  async function showSection(): Promise<void> {
    const position = now?.sections[selected];
    if (folder === null || position === undefined || shownStem === position.section) {
      return;
    }
    const of = folder;
    const stem = position.section;
    shownStem = stem;
    viewer.setLabel(stem);
    viewer.setSource(null);
    noTiles.hidden = true;
    noTiles.setAttribute("href", sectionHash(of, stem));
    const outcome = await shell.invoke("shell.tileMeta", { folder: of, stem });
    if (shownStem !== stem || folder !== of) {
      return;
    }
    const answer = outcome.ok ? tilesAnswer(outcome.result) : null;
    if (answer === null || answer.tiles !== "ready") {
      viewer.element.hidden = true;
      noTiles.textContent = keeper.waiting(of, stem) ? "Preparing image" : "No tiles yet";
      noTiles.hidden = false;
      return;
    }
    viewer.element.hidden = false;
    viewer.setChannels(defaultChannels(answer.pyramid.channels));
    viewer.setSource({ pyramid: answer.pyramid, base: tilesBase(of, stem), revision: ++revision });
  }

  function showAgain(of: string, stem: string | null): void {
    if (of === folder && shownStem !== null && (stem === null ? !noTiles.hidden : stem === shownStem)) {
      shownStem = null;
      void showSection();
    }
  }

  keeper.onSettled(showAgain);
  keeper.onChange((of) => {
    showAgain(of, null);
  });

  function select(index: number): void {
    if (now === null || index < 0 || index >= now.sections.length || index === selected) {
      return;
    }
    selected = index;
    render();
    void showSection();
    slice(0);
  }

  function edit(change: (positions: Positions) => Positions): void {
    if (now === null || saving) {
      return;
    }
    now = change(now);
    failure = null;
    render();
    slice(SLICE_DELAY_MS);
  }

  /**
   * Accept one section as it stands, or every section when none is named,
   * which saves whatever was changed with it. `moveOn` then shows the next
   * section that is not accepted.
   */
  async function acceptNow(index: number | null, moveOn: boolean): Promise<void> {
    if (folder === null || saved === null || now === null || saving) {
      return;
    }
    const asking = asked;
    saving = true;
    render();
    const outcome = await shell.invoke("review.positions.set", acceptParams(folder, saved, now, index));
    if (asking !== asked) {
      return;
    }
    saving = false;
    const answered = outcome.ok ? parsePositions(outcome.result) : null;
    if (answered === null) {
      failure = outcome.ok ? NOT_SAVED : failureSentence(outcome.error, NOT_SAVED);
      render();
      return;
    }
    failure = null;
    saved = answered;
    now = answered;
    const next = moveOn ? nextUnaccepted(answered, selected) : selected;
    if (next === selected) {
      render();
    } else {
      select(next);
    }
  }

  async function load(of: string): Promise<void> {
    const asking = ++asked;
    folder = of;
    saved = null;
    now = null;
    selected = 0;
    saving = false;
    failure = null;
    shownStem = null;
    meta.textContent = "";
    back.setAttribute("href", projectHash(of));
    viewer.setSource(null);
    render();
    void keeper.keep(of);
    const outcome = await shell.invoke("review.positions.get", { folder: of });
    if (asking !== asked) {
      return;
    }
    const answered = outcome.ok ? parsePositions(outcome.result) : null;
    if (answered === null || answered.sections.length === 0) {
      failure = outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ);
      render();
      return;
    }
    saved = answered;
    now = answered;
    render();
    void showSection();
    slice(0);
  }

  function onKey(event: KeyboardEvent): void {
    const target = event.target;
    if (now === null || event.altKey || event.ctrlKey || event.metaKey || target instanceof HTMLInputElement || target instanceof HTMLSelectElement) {
      return;
    }
    // The viewer moves its image with the same keys while it has the focus.
    if (target instanceof Node && viewer.element.contains(target)) {
      return;
    }
    const move = keyMove(event.key);
    if (move === null) {
      return;
    }
    event.preventDefault();
    if ("accept" in move) {
      if (saved !== null && isUnaccepted(saved, now, selected)) {
        void acceptNow(selected, true);
      } else {
        select(nextUnaccepted(now, selected));
      }
    } else if ("section" in move) {
      select(selected + move.section);
    } else {
      const position = now.sections[selected];
      if (position !== undefined) {
        edit((positions) => withAp(positions, selected, position.ap + move.ap));
      }
    }
  }

  return {
    element,
    heading,
    open: (of) => {
      void load(of);
    },
    shown: () => {
      window.addEventListener("keydown", onKey);
    },
    hidden: () => {
      window.removeEventListener("keydown", onKey);
      asked += 1;
      sliceAsked += 1;
      if (sliceTimer !== null) {
        clearTimeout(sliceTimer);
        sliceTimer = null;
      }
      folder = null;
      viewer.setSource(null);
    },
  };
}
