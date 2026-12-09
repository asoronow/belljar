import type { InvokeOutcome, ShellApi } from "../api.mjs";
import { actionBanner, noteBanner, progressBanner, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { projectHash } from "./projects-model.mjs";
import {
  buildFailure,
  buildFraction,
  isSuperseded,
  positionText,
  sectionMeta,
} from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";
import {
  TINTS,
  defaultChannels,
  parsePyramid,
  tilesBase,
  tintCss,
  tintName,
  zoomText,
  type ChannelSetting,
} from "./viewer-model.mjs";
import { createViewer } from "./viewer.mjs";

export interface SectionScreen extends Screen {
  /** Show one section of the project of a folder. */
  open(folder: string, stem: string): void;
}

const BUILD = "view.build_tiles";
/** The meta can be gone for the moment in which the tiles are being replaced. */
const META_RETRY_DELAYS_MS = [100, 250, 500];

function pause(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** One section: its image in the viewer, with its channels, or the one thing that stands in the way of it. */
export function createSectionScreen(shell: ShellApi): SectionScreen {
  // An answer for a section asked for earlier, or after the screen was left, is not shown.
  let asked = 0;
  let current: { readonly folder: string; readonly stem: string } | null = null;
  let revision = 0;
  let channels: ChannelSetting[] = [];
  let building: ProgressBanner | null = null;
  /** The builds that are not answered yet, by section: leaving the screen does not stop one. */
  const builds = new Map<string, Promise<InvokeOutcome>>();

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Section");
  const meta = el("p", { class: "screen__meta" });
  const back = el("a", { class: "button button--quiet", href: "#projects" }, "Back");
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const channelBar = el("div", { class: "channels", role: "group", "aria-label": "Channels" });
  const zoom = el("span", { class: "viewer-status__item" });
  const position = el("span", { class: "viewer-status__item" });
  const status = el("div", { class: "viewer-status" }, zoom, position);
  const viewer = createViewer({ label: "Section image" });
  const stage = el("div", { class: "stage", hidden: "" }, el("div", { class: "stage__bar" }, channelBar, status), viewer.element);
  const element = el(
    "div",
    { class: "screen screen--stage" },
    el("div", { class: "screen__top" }, el("div", { class: "screen__title" }, heading, meta), back),
    bannerSlot,
    stage,
  );

  viewer.onView((view) => {
    zoom.textContent = `ZOOM ${zoomText(view.scale)}`;
  });
  viewer.onPointer((report) => {
    position.textContent = positionText(report.pixel);
  });
  viewer.onTiles((report) => {
    if (current !== null && building === null && report.missing > 0) {
      banner(
        actionBanner({
          tone: "warn",
          text: "Some tiles are missing",
          action: { label: "Build tiles", variant: "primary", onPress: build },
        }),
      );
    }
  });

  function banner(content: HTMLElement | null): void {
    const hadFocus = bannerSlot.contains(document.activeElement);
    bannerSlot.replaceChildren(...(content === null ? [] : [content]));
    // The button that was pressed is gone; the focus goes to the top of the screen, not nowhere.
    if (hadFocus && !bannerSlot.contains(document.activeElement)) {
      heading.focus();
    }
  }

  function keyOf(folder: string, stem: string): string {
    return JSON.stringify([folder, stem]);
  }

  function renderChannels(): void {
    // One channel has nothing to choose: it is shown, in gray.
    channelBar.replaceChildren(
      ...(channels.length === 1
        ? []
        : channels.map((setting, index) => {
            const name = `Channel ${String(index + 1)}`;
            const swatch = el("span", { class: "channel__swatch", "aria-hidden": "true" });
            swatch.style.backgroundColor = tintCss(setting.tint);
            const toggle = el(
              "button",
              { type: "button", class: "choice channel__toggle", "aria-pressed": setting.visible ? "true" : "false", "aria-label": name },
              swatch,
              el("span", {}, String(index + 1)),
            );
            toggle.addEventListener("click", () => {
              change(index, { visible: !setting.visible });
            });
            const tint = el(
              "select",
              { class: "channel__tint", "aria-label": `Tint of channel ${String(index + 1)}` },
              ...TINTS.map((named) => {
                const option = el("option", { value: named.name }, named.name);
                option.selected = named.name === tintName(setting.tint);
                return option;
              }),
            );
            tint.addEventListener("change", () => {
              const chosen = TINTS.find((named) => named.name === tint.value);
              if (chosen !== undefined) {
                change(index, { tint: chosen.tint });
              }
            });
            return el("div", { class: "channel" }, toggle, tint);
          })),
    );
  }

  function change(index: number, changed: Partial<ChannelSetting>): void {
    const focused = document.activeElement instanceof HTMLElement ? document.activeElement.getAttribute("aria-label") : null;
    channels = channels.map((setting, at) => (at === index ? { ...setting, ...changed } : setting));
    viewer.setChannels(channels);
    // The controls are made again; the one that was used keeps the focus.
    renderChannels();
    for (const control of channelBar.querySelectorAll<HTMLElement>("[aria-label]")) {
      if (control.getAttribute("aria-label") === focused) {
        control.focus();
      }
    }
  }

  function showMissing(): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(
      actionBanner({
        tone: "warn",
        text: "No tiles yet",
        action: { label: "Build tiles", variant: "primary", onPress: build },
      }),
    );
  }

  function showFailure(text: string): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(actionBanner({ tone: "fail", text, action: { label: "Try again", variant: "primary", onPress: build } }));
  }

  async function readMeta(folder: string, stem: string, asking: number): Promise<InvokeOutcome | null> {
    for (let attempt = 0; ; attempt++) {
      const outcome = await shell.invoke("shell.tileMeta", { folder, stem });
      if (asking !== asked) {
        return null;
      }
      const delay = META_RETRY_DELAYS_MS[attempt];
      if (!outcome.ok || outcome.result !== null || delay === undefined) {
        return outcome;
      }
      await pause(delay);
      if (asking !== asked) {
        return null;
      }
    }
  }

  async function load(folder: string, stem: string, asking: number): Promise<void> {
    const outcome = await readMeta(folder, stem, asking);
    if (outcome === null) {
      return;
    }
    if (!outcome.ok) {
      stage.hidden = true;
      banner(noteBanner("fail", outcome.error.message));
      return;
    }
    if (outcome.result === null) {
      showMissing();
      return;
    }
    const pyramid = parsePyramid(outcome.result);
    if (pyramid === null) {
      showFailure("The tiles cannot be read");
      return;
    }
    if (channels.length !== pyramid.channels) {
      channels = defaultChannels(pyramid.channels);
    }
    banner(null);
    meta.textContent = sectionMeta({ ...pyramid });
    renderChannels();
    stage.hidden = false;
    viewer.setChannels(channels);
    viewer.setSource({ pyramid, base: tilesBase(folder, stem), revision: ++revision });
    position.textContent = positionText(null);
  }

  async function follow(folder: string, stem: string, asking: number, running: Promise<InvokeOutcome>): Promise<void> {
    stage.hidden = true;
    viewer.setSource(null);
    building = progressBanner({
      label: "Cancel",
      variant: "quiet",
      onPress: () => {
        void shell.invoke("shell.cancel", { method: BUILD });
      },
    });
    building.update("Building tiles", null);
    banner(building.element);
    const outcome = await running;
    if (asking !== asked) {
      return;
    }
    building = null;
    if (!outcome.ok) {
      if (isSuperseded(outcome)) {
        showMissing();
      } else {
        showFailure(outcome.error.message);
      }
      return;
    }
    const failure = buildFailure(outcome.result, stem);
    if (failure !== null) {
      showFailure(failure);
      return;
    }
    await load(folder, stem, asking);
  }

  function build(): void {
    if (current === null) {
      return;
    }
    const { folder, stem } = current;
    const key = keyOf(folder, stem);
    let running = builds.get(key);
    if (running === undefined) {
      const started = shell.invoke(BUILD, { folder, sections: [stem] });
      running = started;
      builds.set(key, started);
      void started.finally(() => {
        if (builds.get(key) === started) {
          builds.delete(key);
        }
      });
    }
    void follow(folder, stem, asked, running);
  }

  function open(folder: string, stem: string): void {
    const asking = ++asked;
    current = { folder, stem };
    building = null;
    channels = [];
    heading.textContent = stem;
    document.title = `${stem} · Belljar`;
    meta.textContent = "";
    back.setAttribute("href", projectHash(folder));
    stage.hidden = true;
    viewer.setSource(null);
    banner(null);
    const running = builds.get(keyOf(folder, stem));
    if (running === undefined) {
      void load(folder, stem, asking);
    } else {
      void follow(folder, stem, asking, running);
    }
  }

  shell.onProgress((progress) => {
    if (building !== null && current !== null && progress.method === BUILD && (progress.section === null || progress.section === current.stem)) {
      building.update("Building tiles", buildFraction(progress.current, progress.total));
    }
  });

  return {
    element,
    heading,
    open,
    hidden: () => {
      asked += 1;
      current = null;
      building = null;
      viewer.setSource(null);
    },
  };
}
