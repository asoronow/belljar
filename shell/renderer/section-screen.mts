import type { InvokeOutcome, ShellApi } from "../api.mjs";
import { actionBanner, choiceGroup, noteBanner, progressBanner, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { projectHash } from "./projects-model.mjs";
import {
  IMAGE_CHOICES,
  NOT_BUILT,
  buildFailure,
  buildFraction,
  hasDetectionImage,
  isSuperseded,
  positionText,
  sectionMeta,
  tilesAnswer,
  type SectionImage,
} from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";
import type { TileKeeper } from "./tile-keeper.mjs";
import {
  TINTS,
  defaultChannels,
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

interface ChannelControl {
  readonly toggle: HTMLButtonElement;
  readonly swatch: HTMLElement;
  readonly tint: HTMLSelectElement;
}

/** One section: its image in the viewer, with its channels, or the one thing that stands in the way of it. */
export function createSectionScreen(shell: ShellApi, keeper: TileKeeper): SectionScreen {
  // An answer for a section asked for earlier, or after the screen was left, is not shown.
  let asked = 0;
  let current: { readonly folder: string; readonly stem: string } | null = null;
  let revision = 0;
  let channels: ChannelSetting[] = [];
  /** Which of the two images of the section is shown, and the channels as they were set for the other. */
  let shown: SectionImage = "alignment";
  let otherChannels: ChannelSetting[] = [];
  let controls: ChannelControl[] = [];
  let building: ProgressBanner | null = null;
  /** The builds that are not answered yet, by section: leaving the screen does not stop one. */
  const builds = new Map<string, Promise<InvokeOutcome>>();
  /**
   * The sections whose build the user stopped here. Stopping stops every
   * build under way, and only the section it was pressed on says so.
   */
  const stopped = new Set<string>();

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Section");
  const meta = el("p", { class: "screen__meta" });
  const back = el("a", { class: "button button--quiet", href: "#projects" }, "Back");
  const images = choiceGroup("section-image", IMAGE_CHOICES, (image) => {
    if (current !== null && image !== shown) {
      [channels, otherChannels] = [otherChannels, channels];
      shown = image;
      images.select(image);
      renderChannels();
      void load(current.folder, current.stem, ++asked, true);
    }
  });
  images.element.hidden = true;
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const channelBar = el("div", { class: "channels", role: "group", "aria-label": "Channels" });
  const zoom = el("span", { class: "viewer-status__item" });
  const position = el("span", { class: "viewer-status__item" });
  const status = el("div", { class: "viewer-status" }, zoom, position);
  const viewer = createViewer({ label: "Section" });
  const stage = el("div", { class: "stage", hidden: "" }, el("div", { class: "stage__bar" }, channelBar, status), viewer.element);
  const element = el(
    "div",
    { class: "screen screen--stage" },
    el("div", { class: "screen__top" }, el("div", { class: "screen__title" }, heading, meta),
      el("span", { class: "visually-hidden", id: "section-image" }, "Image"),
      images.element,
      back,
    ),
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
    if (current !== null && building === null && report.missing > 0 && !keeper.waiting(current.folder, current.stem)) {
      banner(
        actionBanner({
          tone: "warn",
          text: "Some tiles are missing",
          action: { label: "Build tiles", variant: "primary", onPress: build },
        }),
      );
    }
  });

  viewer.onUnavailable(() => {
    stage.hidden = true;
    banner(noteBanner("fail", "The image cannot be shown"));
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

  /** Make the controls of the channels; they are made again only when the count of channels changes. */
  function renderChannels(): void {
    // One channel has nothing to choose: it is shown, in gray.
    controls =
      channels.length === 1
        ? []
        : channels.map((_setting, index) => {
            const swatch = el("span", { class: "channel__swatch", "aria-hidden": "true" });
            const toggle = el(
              "button",
              { type: "button", class: "choice channel__toggle", "aria-label": `Channel ${String(index + 1)}` },
              swatch,
              el("span", {}, String(index + 1)),
            );
            toggle.addEventListener("click", () => {
              change(index, { visible: channels[index]?.visible !== true });
            });
            const tint = el(
              "select",
              { class: "channel__tint", "aria-label": `Tint of channel ${String(index + 1)}` },
              ...TINTS.map((named) => el("option", { value: named.name }, named.name)),
            );
            tint.addEventListener("change", () => {
              const chosen = TINTS.find((named) => named.name === tint.value);
              if (chosen !== undefined) {
                change(index, { tint: chosen.tint });
              }
            });
            return { toggle, swatch, tint };
          });
    channelBar.replaceChildren(...controls.map((control) => el("div", { class: "channel" }, control.toggle, control.tint)));
    syncChannels();
  }

  function syncChannels(): void {
    for (const [index, control] of controls.entries()) {
      const setting = channels[index];
      if (setting !== undefined) {
        control.toggle.setAttribute("aria-pressed", setting.visible ? "true" : "false");
        control.swatch.style.backgroundColor = tintCss(setting.tint);
        control.tint.value = tintName(setting.tint);
      }
    }
  }

  function change(index: number, changed: Partial<ChannelSetting>): void {
    channels = channels.map((setting, at) => (at === index ? { ...setting, ...changed } : setting));
    viewer.setChannels(channels);
    syncChannels();
  }

  function showMissing(text = "No tiles yet"): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(actionBanner({ tone: "warn", text, action: { label: "Build tiles", variant: "primary", onPress: build } }));
  }

  function showPreparing(): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(el("p", { class: "banner-slot__note" }, "Preparing the image"));
  }

  function showUnknown(): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(
      actionBanner({
        tone: "warn",
        text: "Open this project from Projects",
        action: {
          label: "Projects",
          variant: "primary",
          onPress: () => {
            window.location.hash = "#projects";
          },
        },
      }),
    );
  }

  function showFailure(text: string, label = "Try again"): void {
    stage.hidden = true;
    viewer.setSource(null);
    banner(actionBanner({ tone: "fail", text, action: { label, variant: "primary", onPress: build } }));
  }

  async function readMeta(folder: string, stem: string, asking: number): Promise<InvokeOutcome | null> {
    for (let attempt = 0; ; attempt++) {
      const outcome = await shell.invoke("shell.tileMeta", { folder, stem, detection: shown === "detection" });
      if (asking !== asked) {
        return null;
      }
      const delay = META_RETRY_DELAYS_MS[attempt];
      if (!outcome.ok || tilesAnswer(outcome.result).tiles !== "none" || delay === undefined || keeper.waiting(folder, stem)) {
        return outcome;
      }
      if (bannerSlot.childElementCount === 0) {
        banner(el("p", { class: "banner-slot__note" }, "Looking for tiles"));
      }
      await pause(delay);
      if (asking !== asked) {
        return null;
      }
    }
  }

  /** `built` says the server has just built the tiles or given them up, so how they stand is not asked of it again. */
  async function load(folder: string, stem: string, asking: number, built = false): Promise<void> {
    if (!built) {
      await keeper.keep(folder);
      if (asking !== asked) {
        return;
      }
    }
    const outcome = await readMeta(folder, stem, asking);
    if (outcome === null) {
      return;
    }
    if (!outcome.ok) {
      if (outcome.error.kind === "unknown-folder") {
        showUnknown();
      } else {
        stage.hidden = true;
        banner(noteBanner("fail", failureSentence(outcome.error, "The tiles cannot be read")));
      }
      return;
    }
    const answer = tilesAnswer(outcome.result);
    if (answer.tiles === "none") {
      if (keeper.waiting(folder, stem)) {
        showPreparing();
      } else {
        showMissing();
      }
      return;
    }
    if (answer.tiles === "unreadable") {
      showFailure("The tiles cannot be read", "Build tiles");
      return;
    }
    const { pyramid } = answer;
    if (channels.length !== pyramid.channels) {
      channels = defaultChannels(pyramid.channels);
      renderChannels();
    }
    banner(null);
    meta.textContent = sectionMeta({ ...pyramid });
    stage.hidden = false;
    viewer.setChannels(channels);
    viewer.setSource({ pyramid, base: tilesBase(folder, stem, shown === "detection"), revision: ++revision });
    position.textContent = positionText(null);
  }

  async function follow(folder: string, stem: string, asking: number, running: Promise<InvokeOutcome>): Promise<void> {
    stage.hidden = true;
    viewer.setSource(null);
    building = progressBanner({
      label: "Cancel",
      variant: "quiet",
      onPress: () => {
        stopped.add(keyOf(folder, stem));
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
      if (!isSuperseded(outcome)) {
        showFailure(failureSentence(outcome.error, NOT_BUILT));
      } else if (stopped.has(keyOf(folder, stem))) {
        showMissing("Building stopped");
      } else {
        // Stopped from another section: what is on the disk says how this one stands.
        await load(folder, stem, asking);
      }
      return;
    }
    const failure = buildFailure(outcome.result, stem);
    if (failure !== null) {
      showFailure(failure);
      return;
    }
    await load(folder, stem, asking, true);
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
        // The answer is shown before this runs; a section opened afterwards shows how it stands.
        stopped.delete(key);
      });
    }
    void follow(folder, stem, asked, running);
  }

  function open(folder: string, stem: string): void {
    const asking = ++asked;
    current = { folder, stem };
    building = null;
    shown = "alignment";
    otherChannels = [];
    images.select(shown);
    images.element.hidden = true;
    void shell.invoke("view.tiles_status", { folder, sections: [stem] }).then((told) => {
      if (asking === asked || (current?.folder === folder && current.stem === stem)) {
        images.element.hidden = !(told.ok && hasDetectionImage(told.result, stem));
      }
    });
    channels = [];
    controls = [];
    channelBar.replaceChildren();
    viewer.setLabel(stem);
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

  keeper.onSettled((folder, stem) => {
    if (building === null && current !== null && current.folder === folder && current.stem === stem) {
      void load(folder, stem, asked, true);
    }
  });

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
