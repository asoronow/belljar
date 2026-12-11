import type { ShellApi } from "../api.mjs";
import { createAtlasesPanel } from "./atlases-panel.mjs";
import { actionBanner, noteBanner, panel, progressBanner, statusMark, tile, type ProgressBanner } from "./components.mjs";
import { createDefaultsPanel } from "./defaults-panel.mjs";
import { el } from "./dom.mjs";
import { createSetupController } from "./setup-controller.mjs";
import type { SettingsStore } from "./stores/settings-store.mjs";
import { formatBytes, viewOf, type BannerAction, type FileRow, type Mark } from "./setup-model.mjs";

const WAITING: Mark = { tone: "plain", icon: "half", word: "WAITING" };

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
 * `onSummary` the one-word state of the whole system each time that changes,
 * with whether the app lacks something it needs to run: null while that is
 * being found out.
 */
export function createSetupScreen(shell: ShellApi, settings: SettingsStore, onSummary: (mark: Mark, needed: boolean | null) => void): Screen {
  let running: ProgressBanner | null = null;
  let runningCancel: string | null = null;
  let asked: string | null = null;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Setup");
  // The slot stays in the page and only what is in it changes: a live region is read out
  // when its content changes, not when it is itself put in.
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const tiles = el("dl", { class: "tiles" });
  const files = el("ul", { class: "file-list" });
  const atlasesPanel = createAtlasesPanel((range, action) => {
    controller.atlasAction(range, action);
  });
  const defaultsPanel = createDefaultsPanel(settings);
  const element = el(
    "div",
    { class: "screen" },
    heading,
    bannerSlot,
    tiles,
    el(
      "div",
      { class: "setup-columns" },
      el("div", { class: "setup-columns__main" }, panel({ heading: "MODELS AND ADULT ATLAS", headingId: "setup-files" }, files), atlasesPanel.element),
      defaultsPanel.element,
    ),
  );

  const act: Readonly<Record<BannerAction, () => void>> = {
    setup: () => {
      controller.setUp();
    },
    restart: () => {
      controller.restartServer();
    },
  };
  const cancel = {
    label: "Cancel",
    variant: "quiet",
    onPress: () => {
      controller.stop();
    },
  } as const;

  function renderBanner(banner: ReturnType<typeof viewOf>["banner"]): void {
    const hadFocus = bannerSlot.contains(document.activeElement);
    if (banner === null) {
      running = null;
      asked = null;
      bannerSlot.replaceChildren();
    } else if (banner.kind === "progress") {
      asked = null;
      if (running === null || runningCancel !== banner.cancel) {
        runningCancel = banner.cancel;
        running = banner.cancel === "offered" ? progressBanner(cancel) : progressBanner();
        bannerSlot.replaceChildren(running.element);
      }
      if (banner.cancel === "stopping") {
        running.update("Cancelling", null);
      } else {
        running.update(banner.text, banner.fraction, banner.detail);
      }
    } else if (banner.kind === "stalled") {
      running = null;
      if (asked !== banner.text) {
        asked = banner.text;
        bannerSlot.replaceChildren(
          actionBanner({
            tone: "warn",
            text: banner.text,
            action: {
              label: "Retry",
              variant: "primary",
              onPress: () => {
                controller.retry();
              },
            },
            secondary: cancel,
          }),
        );
      }
    } else if (banner.kind === "note") {
      running = null;
      if (asked !== banner.text) {
        asked = banner.text;
        bannerSlot.replaceChildren(noteBanner("warn", banner.text));
      }
    } else {
      running = null;
      // Built again only when it says something else, so that the button keeps the focus and
      // the same words are not read out twice.
      const asking = `${banner.action}:${banner.label}:${banner.text}:${String(banner.waiting)}`;
      if (asked !== asking) {
        asked = asking;
        bannerSlot.replaceChildren(
          actionBanner({
            tone: banner.label === "Set up" ? "warn" : "fail",
            text: banner.text,
            action: { label: banner.label, variant: "primary", onPress: act[banner.action] },
            ...(banner.waiting ? { waiting: WAITING } : {}),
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
    const view = viewOf(controller.state());
    renderBanner(view.banner);
    tiles.replaceChildren(...view.tiles.map(tile));
    files.replaceChildren(...view.files.map(fileRow));
    // The button that was pressed is gone; the focus goes to the top of the screen, not nowhere.
    if (atlasesPanel.render(controller.rows())) {
      heading.focus();
    }
    onSummary(view.summary, view.needed);
  }

  let made = false;
  const controller = createSetupController(shell, {
    onChange: () => {
      // The server may tell its state while the controller is still being made.
      if (made) {
        render();
      }
    },
    onReady: () => defaultsPanel.load(),
  });
  made = true;
  render();
  // What runs is seen to move, or to have stalled, by the time that passes.
  window.setInterval(() => {
    controller.tick();
  }, 1000);

  return { element, heading };
}
