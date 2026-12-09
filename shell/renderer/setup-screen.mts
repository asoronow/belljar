import type { ShellApi } from "../api.mjs";
import { actionBanner, panel, progressBanner, statusMark, tile, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import {
  INITIAL_SETUP,
  fetchSucceeded,
  formatBytes,
  fractionOf,
  missingIn,
  parseAtlasFiles,
  parseModelFiles,
  systemAfter,
  viewOf,
  type BannerAction,
  type FileGroup,
  type FileRow,
  type Mark,
  type SetupState,
} from "./setup-model.mjs";

const FETCH_METHODS = { models: "models.fetch", atlas: "atlas.fetch" } as const;
const FETCH_ORDER: readonly FileGroup[] = ["models", "atlas"];

function fileRow(row: FileRow): HTMLElement {
  return el(
    "li",
    { class: "file-row" },
    statusMark(
      row.ready ? { tone: "good", icon: "check", word: "READY" } : { tone: "fail", icon: "cross", word: "MISSING" },
    ),
    el("span", { class: "file-row__name" }, row.label),
    el("span", { class: "file-row__size" }, row.sizeBytes === null ? "" : formatBytes(row.sizeBytes)),
  );
}

export interface Screen {
  readonly element: HTMLElement;
  readonly heading: HTMLElement;
  /** Called each time the screen is put in the window. */
  readonly shown?: () => void;
  /** Called each time the screen is taken out of the window. */
  readonly hidden?: () => void;
}

/**
 * The Setup screen. It follows the state of the server by itself, and tells
 * `onSummary` the one-word state of the whole system each time that changes.
 */
export function createSetupScreen(shell: ShellApi, onSummary: (mark: Mark) => void): Screen {
  let state: SetupState = INITIAL_SETUP;
  let running: ProgressBanner | null = null;
  let asked: string | null = null;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Setup");
  // The slot stays in the page and only what is in it changes: a live region is read out
  // when its content changes, not when it is itself put in.
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const tiles = el("dl", { class: "tiles" });
  const files = el("ul", { class: "file-list" });
  const element = el(
    "div",
    { class: "screen" },
    heading,
    bannerSlot,
    tiles,
    panel({ heading: "MODELS AND ADULT ATLAS", headingId: "setup-files" }, files),
  );

  const act: Readonly<Record<BannerAction, () => void>> = {
    fetch: () => {
      void fetchMissing();
    },
    restart: () => {
      void shell.invoke("shell.restartServer");
    },
  };

  function renderBanner(banner: ReturnType<typeof viewOf>["banner"]): void {
    const hadFocus = bannerSlot.contains(document.activeElement);
    if (banner === null) {
      running = null;
      asked = null;
      bannerSlot.replaceChildren();
    } else if (banner.kind === "progress") {
      asked = null;
      if (running === null) {
        running = progressBanner();
        bannerSlot.replaceChildren(running.element);
      }
      running.update(banner.text, banner.fraction);
    } else {
      running = null;
      // Built again only when it says something else, so that the button keeps the focus and
      // the same words are not read out twice.
      const asking = `${banner.action}:${banner.label}:${banner.text}`;
      if (asked !== asking) {
        asked = asking;
        bannerSlot.replaceChildren(
          actionBanner({
            tone: "fail",
            text: banner.text,
            action: { label: banner.label, variant: "primary", onPress: act[banner.action] },
          }),
        );
      }
    }
    // The button that was pressed is gone; the focus goes to the top of the screen, not nowhere.
    if (hadFocus && !bannerSlot.contains(document.activeElement)) {
      heading.focus();
    }
  }

  function render(): void {
    const view = viewOf(state);
    renderBanner(view.banner);
    tiles.replaceChildren(...view.tiles.map(tile));
    files.replaceChildren(...view.files.map(fileRow));
    onSummary(view.summary);
  }

  function set(change: Partial<SetupState>): void {
    state = { ...state, ...change };
    render();
  }

  async function loadSystem(): Promise<void> {
    const outcome = await shell.invoke("system.status");
    set({ system: systemAfter(outcome, state.system) });
  }

  async function load(): Promise<void> {
    const [models, atlas] = await Promise.all([shell.invoke("models.status"), shell.invoke("atlas.status")]);
    set({
      models: models.ok ? parseModelFiles(models.result) : state.models,
      atlas: atlas.ok ? parseAtlasFiles(atlas.result) : state.atlas,
    });
    // Asked last: the first answer takes the server a few seconds, during which it reads nothing else.
    await loadSystem();
  }

  async function fetchMissing(): Promise<void> {
    if (state.activity !== null) {
      return;
    }
    let failed = false;
    for (const group of FETCH_ORDER) {
      if (missingIn(state[group]).length === 0) {
        continue;
      }
      set({ activity: { group, fraction: null }, fetchFailed: false });
      const outcome = await shell.invoke(FETCH_METHODS[group]);
      if (!outcome.ok) {
        failed = true;
        continue;
      }
      const rows = group === "models" ? parseModelFiles(outcome.result) : parseAtlasFiles(outcome.result);
      if (rows !== null) {
        set({ [group]: rows });
      }
      failed ||= !fetchSucceeded(outcome.result);
    }
    set({ activity: null, fetchFailed: failed });
    await loadSystem();
  }

  shell.onServerState((server) => {
    set({ server });
    if (server === "ready") {
      void load();
    }
  });
  shell.onProgress((progress) => {
    const activity = state.activity;
    if (activity !== null && progress.method === FETCH_METHODS[activity.group]) {
      set({ activity: { group: activity.group, fraction: fractionOf(progress.current, progress.total) } });
    }
  });
  render();

  return { element, heading };
}
