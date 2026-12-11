import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi, Unsubscribe } from "../../api.mjs";
import {
  acceptAll,
  alignAgain,
  labelPixel,
  neighbour,
  nextToReview,
  parseOutlines,
  parseReview,
  regionId,
  regionText,
  reviewDone,
  withStale,
  type Outlines,
  type ReviewSection,
  type Verdict,
} from "../alignment-model.mjs";
import { failureSentence } from "../failure.mjs";
import type { OutlineQueue } from "../outline-queue.mjs";
import { pictureOf } from "../review-thumbnails.mjs";
import { failedSections, runError } from "../run-model.mjs";
import { isSuperseded, tilesAnswer } from "../section-model.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import type { Point, Pyramid } from "../viewer-model.mjs";
import type { PointerReport } from "../viewer.mjs";
import { editsDirty, type LabelEditsStore } from "./label-edits-store.mjs";

const NOT_READ = "The review could not be read";
const NOT_KEPT = "The review could not be kept";
const NOT_ALIGNED = "The section could not be aligned";
const ALIGN = "pipeline.align";
/** The longer side the outlines of the section in the viewer are asked for at. */
const OUTLINES_SIZE = 2048;

/** The section the viewer shows, by its tiles. */
export interface ReviewShown {
  readonly stem: string;
  readonly pyramid: Pyramid;
  /** Counts the showings, so that tiles built again are not taken for the ones before. */
  readonly revision: number;
}

/** The outlines of the labels of the section in the viewer, as a picture. */
export interface DrawnOutlines {
  readonly told: Outlines;
  readonly image: ImageBitmap;
}

/** The review of the alignment of one project. */
export interface ReviewState {
  /** The project under review; null before it is opened and once the review was left. */
  readonly folder: string | null;
  readonly sections: readonly ReviewSection[];
  /** The section chosen for the viewer. */
  readonly selected: string | null;
  /** What the viewer shows; null while the chosen section has no tiles to show. */
  readonly shown: ReviewShown | null;
  readonly outlines: DrawnOutlines | null;
  /** The name of the region under the pointer; empty off the brain. */
  readonly region: string;
  /** Why the chosen section is not shown: its tiles are on their way, or there are none. */
  readonly lacking: "preparing" | "missing" | null;
  /** Something that went wrong, to tell until the next section is shown. */
  readonly problem: { readonly kind: "warning" | "error"; readonly text: string } | null;
  /** The run that aligns one section again, with the section it is of. */
  readonly aligning: { readonly id: string; readonly stem: string } | null;
  /** How many times the thumbnail of each section was to be drawn again. */
  readonly redrawn: Readonly<Record<string, number>>;
  /** Read the review of a project and show its first section to review. */
  open(folder: string): Promise<void>;
  /** Leave the review: answers still on their way are not taken. */
  close(): void;
  /** Show a section in the viewer; unsaved edits keep theirs on screen. */
  select(stem: string): Promise<void>;
  /** Show the aligned section before or after the chosen one. */
  step(by: -1 | 1): void;
  /** Say of the chosen section that its alignment is accepted or flagged; accepting moves on. */
  say(verdict: Verdict): Promise<void>;
  /** Accept every aligned section nothing was said of. */
  acceptAll(): Promise<void>;
  /** Align the chosen section again whatever stands for it, and take away what was said of it. */
  alignAgain(): Promise<void>;
  /** Build the tiles of the chosen section and show it once they are there. */
  buildTiles(): void;
  /** Save the edits of the labels, and draw the outlines and the thumbnail from them. */
  saveEdits(): Promise<void>;
  /** Take a report of the pointer over the section, and tell the region it is on. */
  pointAt(report: PointerReport): void;
}

/** The store of the review of an alignment. */
export type ReviewStore = StoreApi<ReviewState>;

/**
 * Make the store of the review of an alignment.
 *
 * @param keeper - What sees that the sections have tiles, and tells when they do.
 * @param edits - The edits of the labels of the section in the viewer, which follow the section shown.
 * @param outlines - The queue the outlines are asked through, shared with the thumbnails.
 */
export function createReviewStore(
  shell: Pick<ShellApi, "invoke" | "run">,
  keeper: Pick<TileKeeper, "keep" | "waiting" | "onChange" | "onSettled">,
  edits: LabelEditsStore,
  outlines: OutlineQueue,
): ReviewStore {
  // An answer for a project or a section asked for earlier, or after the review was left, is not taken.
  let asked = 0;
  let revision = 0;
  /** The pixel of the labels whose region was asked for last, and whether an answer is awaited. */
  let pointed: Point | null = null;
  let asking = false;
  let listening: Unsubscribe[] = [];

  return createStore<ReviewState>()((set, get) => {
    function redraw(stem: string): void {
      set({ redrawn: { ...get().redrawn, [stem]: (get().redrawn[stem] ?? 0) + 1 } });
    }

    /** The sections with those marked whose alignment is of before a change, as the project tells. */
    async function marked(at: string, read: readonly ReviewSection[]): Promise<readonly ReviewSection[]> {
      const status = await shell.invoke("project.status", { folder: at });
      return status.ok ? withStale(read, status.result) : read;
    }

    /** Ask for the outlines of the labels of a section as they are counted, and hold them for the viewer. */
    async function drawOutlines(at: string, stem: string, mine: number): Promise<void> {
      const drawn = await outlines.ask(at, stem, OUTLINES_SIZE, false);
      const told = drawn?.ok === true ? parseOutlines(drawn.result) : null;
      if (mine !== asked) {
        return;
      }
      if (told === null) {
        set({ problem: { kind: "warning", text: "The outlines could not be drawn" } });
        return;
      }
      const image = await pictureOf(told.png);
      if (mine !== asked) {
        image.close();
        return;
      }
      set({ outlines: { told, image } });
    }

    async function select(stem: string): Promise<void> {
      const at = get().folder;
      if (at === null || (editsDirty(edits.getState()) && stem !== get().selected)) {
        return;
      }
      const mine = ++asked;
      pointed = null;
      set({ selected: stem, outlines: null, region: "" });
      const tiles = await shell.invoke("shell.tileMeta", { folder: at, stem });
      if (mine !== asked) {
        return;
      }
      const answer = tiles.ok ? tilesAnswer(tiles.result) : null;
      if (answer === null || answer.tiles !== "ready") {
        set({ shown: null, problem: null, lacking: keeper.waiting(at, stem) ? "preparing" : "missing" });
        edits.getState().show(null);
        return;
      }
      const { pyramid } = answer;
      set({ shown: { stem, pyramid, revision: ++revision }, lacking: null, problem: null });
      edits.getState().show({ folder: at, stem, section: { width: pyramid.width, height: pyramid.height } });
      await drawOutlines(at, stem, mine);
    }

    /** Show the chosen section again once its tiles are there, or are known to be on their way. */
    function showAgain(of: string, stem: string | null): void {
      const { folder, selected, shown } = get();
      if (of === folder && selected !== null && shown === null && (stem === null || stem === selected)) {
        void select(selected);
      }
    }

    /** Send what is said of some sections, and hold the review as the server then has it. */
    async function keep(changes: Readonly<Record<string, Verdict | null>>, moveOn: boolean): Promise<void> {
      const at = get().folder;
      if (at === null || Object.keys(changes).length === 0) {
        return;
      }
      const outcome = await shell.invoke("review.alignment.set", { project: at, sections: changes });
      if (get().folder !== at) {
        return;
      }
      const read = outcome.ok ? parseReview(outcome.result) : null;
      if (read === null) {
        set({ problem: { kind: "error", text: outcome.ok ? NOT_KEPT : failureSentence(outcome.error, NOT_KEPT) } });
        return;
      }
      const sections = await marked(at, read);
      if (get().folder !== at) {
        return;
      }
      set(reviewDone(sections) ? { sections, problem: null } : { sections });
      const { selected } = get();
      const next = moveOn ? nextToReview(sections, selected) : selected;
      if (next !== null && next !== selected) {
        void select(next);
      }
    }

    async function tellRegion(): Promise<void> {
      const { folder, selected } = get();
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
        set({ region: "" });
      } else if (pointed.x !== wanted.x || pointed.y !== wanted.y) {
        void tellRegion();
      } else {
        set({ region: outcome.ok ? regionText(outcome.result) : "" });
        edits.getState().pointedAt(outcome.ok ? regionId(outcome.result) : null);
      }
    }

    return {
      folder: null,
      sections: [],
      selected: null,
      shown: null,
      outlines: null,
      region: "",
      lacking: null,
      problem: null,
      aligning: null,
      redrawn: {},
      async open(at) {
        const mine = ++asked;
        outlines.dropSmall();
        edits.getState().show(null);
        set({ folder: at, sections: [], selected: null, shown: null, outlines: null, region: "", lacking: null, problem: null, redrawn: {} });
        for (const stop of listening) {
          stop();
        }
        listening = [
          keeper.onSettled(showAgain),
          keeper.onSettled((of, stem) => {
            if (of === get().folder) {
              redraw(stem);
            }
          }),
          keeper.onChange((of) => {
            showAgain(of, null);
          }),
        ];
        void keeper.keep(at);
        const outcome = await shell.invoke("review.alignment.get", { project: at });
        if (mine !== asked) {
          return;
        }
        const read = outcome.ok ? parseReview(outcome.result) : null;
        if (read === null) {
          set({ problem: { kind: "error", text: outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ) } });
          return;
        }
        const sections = await marked(at, read);
        if (mine !== asked) {
          return;
        }
        set({ sections });
        const first = nextToReview(sections, null);
        if (first === null) {
          set({ problem: { kind: "warning", text: "No section is aligned yet" } });
          return;
        }
        await select(first);
      },
      close() {
        asked += 1;
        for (const stop of listening) {
          stop();
        }
        listening = [];
        outlines.dropSmall();
        edits.getState().show(null);
        set({ folder: null, shown: null, outlines: null });
      },
      select,
      step(by) {
        const { sections, selected } = get();
        const to = neighbour(sections, selected, by);
        if (to !== null && to !== selected) {
          void select(to);
        }
      },
      async say(verdict) {
        const { selected } = get();
        if (selected !== null) {
          await keep({ [selected]: verdict }, verdict === "accepted");
        }
      },
      acceptAll: () => keep(acceptAll(get().sections), false),
      async alignAgain() {
        const { folder: at, selected: stem, aligning } = get();
        if (at === null || stem === null || aligning !== null || editsDirty(edits.getState())) {
          return;
        }
        const request = alignAgain(at, stem);
        const job = shell.run(ALIGN, request.run);
        set({ aligning: { id: job.id, stem }, problem: null });
        const outcome = await job.done;
        set({ aligning: null });
        const failed = outcome.ok ? (failedSections(outcome.result)[0]?.error ?? runError(outcome.result)) : null;
        const done = outcome.ok && failed === null;
        if (get().folder !== at) {
          return;
        }
        if (!done) {
          if (!isSuperseded(outcome)) {
            set({ problem: { kind: "error", text: outcome.ok ? (failed ?? NOT_ALIGNED) : failureSentence(outcome.error, NOT_ALIGNED) } });
          }
          return;
        }
        // What the review said of the section was said of another alignment.
        await keep(request.clear, false);
        redraw(stem);
        if (get().folder === at && get().selected === stem) {
          await drawOutlines(at, stem, asked);
        }
      },
      buildTiles() {
        const { folder: at, selected: stem } = get();
        if (at === null || stem === null) {
          return;
        }
        set({ lacking: null });
        void shell.run("view.build_tiles", { folder: at, sections: [stem] }).done.then(() => {
          if (get().selected === stem && get().folder === at) {
            void select(stem);
          }
        });
      },
      async saveEdits() {
        if (!(await edits.getState().save())) {
          return;
        }
        const { folder, selected } = get();
        if (folder !== null && selected !== null) {
          redraw(selected);
          await drawOutlines(folder, selected, asked);
        }
      },
      pointAt(report) {
        const { outlines: drawn, shown } = get();
        if (report.pixel === null || drawn === null || shown === null) {
          pointed = null;
          if (get().region !== "") {
            set({ region: "" });
          }
          return;
        }
        const at = labelPixel(report.pixel, shown.pyramid, drawn.told.labels);
        if (pointed?.x !== at.x || pointed.y !== at.y) {
          pointed = at;
          void tellRegion();
        }
      },
    };
  });
}
