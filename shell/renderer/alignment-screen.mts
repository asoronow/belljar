import type { InvokeOutcome, Params, ShellApi } from "../api.mjs";
import {
  acceptAll,
  alignAgain,
  labelPixel,
  neighbour,
  nextToReview,
  opacityOf,
  parseOutlines,
  parseReview,
  regionId,
  regionText,
  reviewDone,
  reviewMark,
  reviewState,
  reviewSummary,
  withStale,
  type Outlines,
  type ReviewSection,
  type Verdict,
} from "./alignment-model.mjs";
import { actionBanner, button, keyLegend, noteBanner, progressBanner, regionTagOf, statusMark, wayBack, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { createLabelEditor } from "./label-editor.mjs";
import { createThumbnails } from "./review-thumbnails.mjs";
import { createRowDivider } from "./row-divider.mjs";
import { projectHash } from "./projects-model.mjs";
import { failedSections, positionsHash, queued, runAfter, runDetail, runError, runFraction, runText, type Running } from "./run-model.mjs";
import { isSuperseded, tilesAnswer } from "./section-model.mjs";
import type { Screen } from "./setup-screen.mjs";
import type { TileKeeper } from "./tile-keeper.mjs";
import { affineOnto, defaultChannels, tilesBase, type Point } from "./viewer-model.mjs";
import { createViewer } from "./viewer.mjs";

export interface AlignmentScreen extends Screen {
  /** Show the review of the alignment of the project of a folder. */
  open(folder: string): void;
}

const NOT_READ = "The review could not be read";
const NOT_KEPT = "The review could not be kept";
const NOT_ALIGNED = "The section could not be aligned";
const ALIGN = "pipeline.align";
const OUTLINES = "labels";
const OUTLINES_SIZE = 2048;

async function pictureOf(png: string): Promise<ImageBitmap> {
  const bytes = Uint8Array.from(atob(png), (character) => character.charCodeAt(0));
  return createImageBitmap(new Blob([bytes], { type: "image/png" }));
}

/**
 * The review of an alignment: the chosen section in the viewer under the
 * outlines of the regions it was given, and under the viewer the sections in
 * one row, each with what was said of it.
 */
export function createAlignmentScreen(shell: ShellApi, keeper: TileKeeper): AlignmentScreen {
  // An answer for a project or a section asked for earlier, or after the screen was left, is not shown.
  let asked = 0;
  let folder: string | null = null;
  let sections: readonly ReviewSection[] = [];
  let selected: string | null = null;
  let revision = 0;
  let shownSize: { readonly width: number; readonly height: number } | null = null;
  let outlines: { readonly told: Outlines; readonly image: ImageBitmap } | null = null;
  /** The pixel of the labels whose region was asked for last, and whether an answer is awaited. */
  let pointed: Point | null = null;
  let asking = false;
  /** The alignment of one section being made again, with the banner that tells of it. */
  let aligning: { readonly stem: string; run: Running; readonly banner: ProgressBanner; cancelling: boolean } | null = null;

  const heading = el("h1", { class: "screen__heading", tabindex: "-1" }, "Review alignment");
  const meta = el("p", { class: "screen__meta" });
  const back = wayBack(() => editor.isDirty());
  const bannerSlot = el("div", { class: "banner-slot", role: "status", "aria-live": "polite" });
  const strip = el("ol", { class: "review-strip", "aria-label": "Sections" });
  const opacity = el("input", { type: "range", min: "0", max: "100", value: "70", id: "alignment-opacity", class: "review-opacity" });
  const region = el("span", { class: "viewer-status__item" });
  const positions = el("a", { class: "button button--quiet", hidden: "" }, "Review positions");
  const accept = button({ label: "Accept", variant: "primary", onPress: () => void say("accepted") });
  const flag = button({ label: "Flag", variant: "quiet", onPress: () => void say("flagged") });
  const all = button({ label: "Accept all", variant: "quiet", onPress: () => void keep(acceptAll(sections), false) });
  const again = button({ label: "Align again", variant: "quiet", onPress: () => void alignSelected() });
  const viewer = createViewer({ label: "Section" });
  /** What the banner last told of the edits; it is touched only when that changes. */
  let noticed: string | null = null;
  const editor = createLabelEditor(shell, viewer, {
    saved: () => {
      if (folder !== null && selected !== null) {
        void drawOutlines(folder, selected, asked);
        thumbnails.refresh(selected);
      }
    },
    changed: () => {
      const notice = editor.notice();
      if ((notice?.text ?? null) !== noticed) {
        noticed = notice?.text ?? null;
        bannerSlot.replaceChildren(...(notice === null ? [] : [noteBanner(notice.tone, notice.text)]));
      }
    },
  });
  const stage = el(
    "div",
    { class: "stage", hidden: "" },
    el(
      "div",
      { class: "stage__bar" },
      accept,
      flag,
      again,
      positions,
      el("label", { class: "review-opacity__label", for: "alignment-opacity" }, "Outlines"),
      opacity,
      el("div", { class: "viewer-status" }, region),
      keyLegend([
        { keys: ["Space"], label: "Accept" },
        { keys: ["F"], label: "Flag" },
        { keys: ["←", "→"], label: "Section" },
      ]),
      all,
    ),
    editor.bar,
    viewer.element,
  );
  const element = el(
    "div",
    { class: "screen screen--stage" },
    el("div", { class: "screen__top" }, back, el("div", { class: "screen__title" }, heading, meta), editor.save),
    bannerSlot,
    stage,
    createRowDivider("alignment", strip),
    strip,
  );

  /**
   * The outlines asked for and not yet answered. The server gives up a
   * request for outlines that waits when another comes in, so they are asked
   * for one at a time: those of the section in the viewer before those of
   * the thumbnails.
   */
  const waiting: { readonly params: Params; answer(outcome: InvokeOutcome | null): void; readonly small: boolean }[] = [];
  let answering = false;

  async function answerOutlines(): Promise<void> {
    if (answering) {
      return;
    }
    answering = true;
    for (let next = waiting.shift(); next !== undefined; next = waiting.shift()) {
      next.answer(await shell.invoke("view.label_outlines", next.params));
    }
    answering = false;
  }

  function askOutlines(at: string, stem: string, maxSize: number, small: boolean): Promise<InvokeOutcome | null> {
    return new Promise((answer) => {
      const asking = { params: { project: at, section: stem, max_size: maxSize }, answer, small };
      if (small) {
        waiting.push(asking);
      } else {
        waiting.unshift(asking);
      }
      void answerOutlines();
    });
  }

  /** Give up the outlines of thumbnails that are not asked of the server yet. */
  function dropThumbnailOutlines(): void {
    for (const asking of waiting.splice(0)) {
      if (asking.small) {
        asking.answer(null);
      } else {
        waiting.push(asking);
      }
    }
  }

  const thumbnails = createThumbnails(shell, strip, (at, stem, maxSize) => askOutlines(at, stem, maxSize, true));

  function current(): ReviewSection | null {
    return sections.find((section) => section.stem === selected) ?? null;
  }

  function render(): void {
    meta.textContent = reviewSummary(sections);
    strip.replaceChildren(
      ...sections.map((section) => {
        const cell = el(
          "button",
          {
            type: "button",
            class: "review-strip__section",
            "data-state": reviewState(section),
            "data-tone": reviewMark(section).tone,
            "aria-pressed": section.stem === selected ? "true" : "false",
          },
          thumbnails.of(section.stem, section.aligned),
          statusMark(reviewMark(section), "bare"),
          el("span", { class: "review-strip__name" }, section.stem, regionTagOf(section.region)),
        );
        if (section.aligned) {
          cell.addEventListener("click", () => {
            void select(section.stem);
          });
        } else {
          cell.setAttribute("aria-disabled", "true");
        }
        return el("li", {}, cell);
      }),
    );
    strip.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
    const shown = current();
    accept.setAttribute("aria-pressed", shown?.review === "accepted" ? "true" : "false");
    flag.setAttribute("aria-pressed", shown?.review === "flagged" ? "true" : "false");
    positions.hidden = shown?.review !== "flagged";
    again.disabled = aligning !== null;
    all.disabled = Object.keys(acceptAll(sections)).length === 0;
  }

  function layOutlines(): void {
    if (outlines === null || shownSize === null) {
      viewer.setOverlay(OUTLINES, null);
      return;
    }
    viewer.setOverlay(OUTLINES, {
      image: outlines.image,
      transform: affineOnto(outlines.told, { x: 0, y: 0, ...shownSize }),
      opacity: opacityOf(opacity.value),
      smooth: false,
    });
  }

  async function select(stem: string): Promise<void> {
    // Edits that are not saved keep their section on screen.
    if (folder === null || (editor.isDirty() && stem !== selected)) {
      return;
    }
    const at = folder;
    const mine = ++asked;
    selected = stem;
    outlines = null;
    shownSize = null;
    pointed = null;
    region.textContent = "";
    viewer.setLabel(stem);
    viewer.setOverlay(OUTLINES, null);
    render();
    const tiles = await shell.invoke("shell.tileMeta", { folder: at, stem });
    if (mine !== asked) {
      return;
    }
    const answer = tiles.ok ? tilesAnswer(tiles.result) : null;
    if (answer === null || answer.tiles === "none" || answer.tiles === "unreadable") {
      stage.hidden = true;
      viewer.setSource(null);
      editor.show(null);
      if (keeper.waiting(at, stem)) {
        bannerSlot.replaceChildren(el("p", { class: "banner-slot__note" }, "Preparing the image"));
        return;
      }
      bannerSlot.replaceChildren(
        actionBanner({
          tone: "warn",
          text: `${stem} · No tiles yet`,
          action: {
            label: "Build tiles",
            variant: "primary",
            onPress: () => {
              bannerSlot.replaceChildren();
              void shell.invoke("view.build_tiles", { folder: at, sections: [stem] }).then(() => {
                if (selected === stem && folder === at) {
                  void select(stem);
                }
              });
            },
          },
        }),
      );
      return;
    }
    tellDone();
    const { pyramid } = answer;
    shownSize = { width: pyramid.width, height: pyramid.height };
    stage.hidden = false;
    viewer.setChannels(defaultChannels(pyramid.channels));
    viewer.setSource({ pyramid, base: tilesBase(at, stem), revision: ++revision });
    editor.show({ folder: at, stem, section: shownSize });
    await drawOutlines(at, stem, mine);
  }

  /** Ask for the outlines of the labels of a section as they are counted, and lay them over it. */
  async function drawOutlines(at: string, stem: string, mine: number): Promise<void> {
    const drawn = await askOutlines(at, stem, OUTLINES_SIZE, false);
    const told = drawn?.ok === true ? parseOutlines(drawn.result) : null;
    if (mine !== asked) {
      return;
    }
    if (told === null) {
      bannerSlot.replaceChildren(noteBanner("warn", "The outlines could not be drawn"));
      return;
    }
    const image = await pictureOf(told.png);
    if (mine !== asked) {
      image.close();
      return;
    }
    outlines = { told, image };
    layOutlines();
  }

  /** Show the chosen section again once its tiles are there, or are known to be on their way. */
  function showAgain(of: string, stem: string | null): void {
    if (of === folder && selected !== null && stage.hidden && (stem === null || stem === selected)) {
      void select(selected);
    }
  }

  keeper.onSettled(showAgain);
  keeper.onSettled((of, stem) => {
    if (of === folder) {
      thumbnails.refresh(stem);
    }
  });
  keeper.onChange((of) => {
    showAgain(of, null);
  });

  /** Send what is said of some sections, and show the review as the server then has it. */
  async function keep(changes: Readonly<Record<string, Verdict | null>>, moveOn: boolean): Promise<void> {
    if (folder === null || Object.keys(changes).length === 0) {
      return;
    }
    const at = folder;
    const outcome = await shell.invoke("review.alignment.set", { project: at, sections: changes });
    if (folder !== at) {
      return;
    }
    const read = outcome.ok ? parseReview(outcome.result) : null;
    if (read === null) {
      bannerSlot.replaceChildren(noteBanner("fail", outcome.ok ? NOT_KEPT : failureSentence(outcome.error, NOT_KEPT)));
      return;
    }
    sections = await marked(at, read);
    if (folder !== at) {
      return;
    }
    const next = moveOn ? nextToReview(sections, selected) : selected;
    if (next !== null && next !== selected) {
      void select(next);
    } else {
      render();
      if (reviewDone(sections)) {
        tellDone();
      }
    }
  }

  /** The sections with those marked whose alignment is of before a change, as the project tells. */
  async function marked(at: string, read: readonly ReviewSection[]): Promise<readonly ReviewSection[]> {
    const status = await shell.invoke("project.status", { folder: at });
    return status.ok ? withStale(read, status.result) : read;
  }

  function tellAligning(): void {
    if (aligning !== null) {
      aligning.banner.update(runText(aligning.run, aligning.cancelling), runFraction(aligning.run), runDetail(aligning.run, Date.now()));
    }
  }

  /**
   * Align the section in the viewer again, whatever stands for it, and show it as the
   * step then left it. What the review said of it is taken away: it was said of another alignment.
   */
  async function alignSelected(): Promise<void> {
    if (folder === null || selected === null || aligning !== null || editor.isDirty()) {
      return;
    }
    const at = folder;
    const stem = selected;
    const request = alignAgain(at, stem);
    const banner = progressBanner({
      label: "Cancel",
      variant: "quiet",
      onPress: () => {
        if (aligning !== null && !aligning.cancelling) {
          aligning.cancelling = true;
          banner.taken();
          tellAligning();
          void shell.invoke("shell.cancel", { method: ALIGN });
        }
      },
    });
    aligning = { stem, run: queued("align", Date.now()), banner, cancelling: false };
    bannerSlot.replaceChildren(banner.element);
    tellAligning();
    render();
    const ticking = setInterval(tellAligning, 1_000);
    const outcome = await shell.invoke(ALIGN, request.run);
    clearInterval(ticking);
    aligning = null;
    const failed = outcome.ok ? (failedSections(outcome.result)[0]?.error ?? runError(outcome.result)) : null;
    const done = outcome.ok && failed === null;
    if (folder !== at) {
      return;
    }
    bannerSlot.replaceChildren(
      ...(done || isSuperseded(outcome) ? [] : [noteBanner("fail", outcome.ok ? (failed ?? NOT_ALIGNED) : failureSentence(outcome.error, NOT_ALIGNED))]),
    );
    if (!done) {
      render();
      return;
    }
    await keep(request.clear, false);
    thumbnails.refresh(stem);
    if (folder === at && selected === stem) {
      await drawOutlines(at, stem, asked);
    }
  }

  /** With nothing else to tell, say that every aligned section was reviewed and lead back to the project. */
  function tellDone(): void {
    const at = folder;
    if (noticed !== null || aligning !== null) {
      return;
    }
    if (at === null || !reviewDone(sections)) {
      bannerSlot.replaceChildren();
      return;
    }
    bannerSlot.replaceChildren(
      actionBanner({
        tone: "good",
        text: "All sections reviewed",
        action: {
          label: "Back to project",
          variant: "primary",
          onPress: () => {
            window.location.hash = projectHash(at);
          },
        },
      }),
    );
  }

  function onKey(event: KeyboardEvent): void {
    const target = event.target;
    const typing = target instanceof HTMLInputElement || target instanceof HTMLSelectElement || target instanceof HTMLTextAreaElement;
    // The viewer moves its image with the arrow keys while it has the focus.
    const viewing = target instanceof Node && viewer.element.contains(target);
    if (selected === null || stage.hidden || typing || event.altKey || event.ctrlKey || event.metaKey) {
      return;
    }
    if (event.key === " ") {
      event.preventDefault();
      void say("accepted");
    } else if (event.key === "f" || event.key === "F") {
      event.preventDefault();
      void say("flagged");
    } else if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && !viewing) {
      event.preventDefault();
      const to = neighbour(sections, selected, event.key === "ArrowLeft" ? -1 : 1);
      if (to !== null && to !== selected) {
        void select(to);
      }
    }
  }

  async function say(verdict: Verdict): Promise<void> {
    if (selected !== null) {
      await keep({ [selected]: verdict }, verdict === "accepted");
    }
  }

  async function load(at: string): Promise<void> {
    const mine = ++asked;
    folder = at;
    dropThumbnailOutlines();
    thumbnails.open(at);
    sections = [];
    selected = null;
    stage.hidden = true;
    viewer.setSource(null);
    editor.show(null);
    bannerSlot.replaceChildren();
    back.setAttribute("href", projectHash(at));
    positions.setAttribute("href", positionsHash(at));
    render();
    void keeper.keep(at);
    const outcome = await shell.invoke("review.alignment.get", { project: at });
    if (mine !== asked) {
      return;
    }
    const read = outcome.ok ? parseReview(outcome.result) : null;
    if (read === null) {
      bannerSlot.replaceChildren(
        !outcome.ok && outcome.error.kind === "unknown-folder"
          ? actionBanner({
              tone: "warn",
              text: "Open this project from Projects",
              action: {
                label: "Projects",
                variant: "primary",
                onPress: () => {
                  window.location.hash = "#projects";
                },
              },
            })
          : noteBanner("fail", outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ)),
      );
      return;
    }
    sections = await marked(at, read);
    if (mine !== asked) {
      return;
    }
    const first = nextToReview(sections, null);
    if (first === null) {
      render();
      bannerSlot.replaceChildren(noteBanner("warn", "No section is aligned yet"));
      return;
    }
    await select(first);
  }

  async function tellRegion(): Promise<void> {
    if (asking || pointed === null || folder === null || selected === null) {
      return;
    }
    const wanted = pointed;
    const mine = asked;
    asking = true;
    const outcome = await shell.invoke("view.label_at", { project: folder, section: selected, x: wanted.x, y: wanted.y });
    asking = false;
    if (mine !== asked) {
      return;
    }
    if (pointed === null) {
      region.textContent = "";
    } else if (pointed.x !== wanted.x || pointed.y !== wanted.y) {
      void tellRegion();
    } else {
      region.textContent = outcome.ok ? regionText(outcome.result) : "";
      editor.pointedAt(outcome.ok ? regionId(outcome.result) : null);
    }
  }

  viewer.onPointer((report) => {
    if (report.pixel === null || outlines === null || shownSize === null) {
      pointed = null;
      region.textContent = "";
      return;
    }
    const at = labelPixel(report.pixel, shownSize, outlines.told.labels);
    if (pointed?.x !== at.x || pointed.y !== at.y) {
      pointed = at;
      void tellRegion();
    }
  });
  opacity.addEventListener("input", layOutlines);
  shell.onProgress((told) => {
    if (aligning !== null && told.method === ALIGN) {
      aligning.run = runAfter(aligning.run, told, Date.now());
      tellAligning();
    }
  });

  return {
    element,
    heading,
    open: (at) => {
      void load(at);
    },
    shown: () => {
      window.addEventListener("keydown", onKey);
    },
    hidden: () => {
      window.removeEventListener("keydown", onKey);
      asked += 1;
      folder = null;
      outlines = null;
      dropThumbnailOutlines();
      thumbnails.open(null);
      editor.show(null);
      viewer.setSource(null);
      viewer.setOverlay(OUTLINES, null);
    },
  };
}
