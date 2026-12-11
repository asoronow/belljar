import { createStore, type StoreApi } from "zustand/vanilla";

import type { InvokeOutcome, ShellApi, Unsubscribe } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import { NOT_BUILT, buildFailure, hasDetectionImage, isSuperseded, sectionMeta, tilesAnswer, type SectionImage } from "../section-model.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import { defaultChannels, tilesBase, type ChannelSetting } from "../viewer-model.mjs";
import type { TilesReport, ViewerSource } from "../viewer.mjs";
import { isActive, type JobsStore } from "./jobs-store.mjs";

const BUILD = "view.build_tiles";
/** The meta can be gone for the moment in which the tiles are being replaced. */
const META_RETRY_DELAYS_MS = [100, 250, 500];

function pause(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The one thing that stands in the way of the image of a section, or that is to be told of it. */
export type SectionNotice =
  | { readonly kind: "none" }
  /** Something to know that asks for nothing. */
  | { readonly kind: "note"; readonly text: string }
  /** The tiles are not there, or not all of them: they can be built. */
  | { readonly kind: "missing"; readonly text: string }
  /** The tiles could not be built or read: building can be tried, under the label given. */
  | { readonly kind: "failed"; readonly text: string; readonly action: string }
  /** A failure nothing here answers. */
  | { readonly kind: "error"; readonly text: string }
  /** The tiles are being built by the run of this id. */
  | { readonly kind: "building"; readonly id: string };

/** One section on screen: which of its images is shown, with which channels, or what stands in the way. */
export interface SectionViewState {
  readonly folder: string | null;
  readonly stem: string | null;
  /** Which of the two images of the section is shown. */
  readonly image: SectionImage;
  /** Whether the section has a detection image to show beside the one it is aligned by. */
  readonly hasDetection: boolean;
  readonly channels: readonly ChannelSetting[];
  /** The size of the image and the count of its channels, in a line. */
  readonly meta: string;
  /** The tiles the viewer shows; null while there are none to show. */
  readonly source: ViewerSource | null;
  readonly notice: SectionNotice;
  /** Show one section of the project of a folder; answered once it is shown, or what stands in the way is told. */
  open(folder: string, stem: string): Promise<void>;
  /** Leave the section: answers still on their way are not taken. A build goes on. */
  close(): void;
  showImage(image: SectionImage): void;
  changeChannel(index: number, changed: Partial<ChannelSetting>): void;
  /** Build the tiles of the section, or follow the build of them that is under way. */
  build(): void;
  /** Stop the build of the tiles that is followed. */
  cancelBuild(): void;
  /** Take what the viewer tells of the loading of its tiles. */
  tilesReported(report: TilesReport): void;
}

/** The store of the single section on screen. */
export type SectionViewStore = StoreApi<SectionViewState>;

/** How a run the store of the runs keeps track of ended, once it has. */
function ended(jobs: Pick<JobsStore, "getState" | "subscribe">, id: string): Promise<InvokeOutcome> {
  return new Promise((resolve) => {
    const told = (): InvokeOutcome | null => jobs.getState().jobs.find((job) => job.id === id)?.outcome ?? null;
    const already = told();
    if (already !== null) {
      resolve(already);
      return;
    }
    const stop = jobs.subscribe(() => {
      const outcome = told();
      if (outcome !== null) {
        stop();
        resolve(outcome);
      }
    });
  });
}

/**
 * Make the store of the section on screen.
 *
 * @param keeper - What sees that the sections have tiles, and tells when they do.
 * @param jobs - The runs of the window, in which a build started on an earlier visit is found again.
 */
export function createSectionViewStore(
  shell: Pick<ShellApi, "invoke" | "run">,
  keeper: Pick<TileKeeper, "keep" | "waiting" | "onSettled">,
  jobs: Pick<JobsStore, "getState" | "subscribe">,
): SectionViewStore {
  // An answer for a section asked for earlier, or after the section was left, is not taken.
  let asked = 0;
  let revision = 0;
  /** The channels as they were set for the image that is not shown. */
  let otherChannels: readonly ChannelSetting[] = [];
  /** The builds the user stopped here: one that ended otherwise without tiles is not told as stopped. */
  const stopped = new Set<string>();
  let listening: Unsubscribe | null = null;

  return createStore<SectionViewState>()((set, get) => {
    function building(): boolean {
      return get().notice.kind === "building";
    }

    function showMissing(text = "No tiles yet"): void {
      set({ source: null, notice: { kind: "missing", text } });
    }

    function showFailure(text: string, action = "Try again"): void {
      set({ source: null, notice: { kind: "failed", text, action } });
    }

    async function readMeta(folder: string, stem: string, asking: number): Promise<InvokeOutcome | null> {
      for (let attempt = 0; ; attempt++) {
        const outcome = await shell.invoke("shell.tileMeta", { folder, stem, detection: get().image === "detection" });
        if (asking !== asked) {
          return null;
        }
        const delay = META_RETRY_DELAYS_MS[attempt];
        if (!outcome.ok || tilesAnswer(outcome.result).tiles !== "none" || delay === undefined || keeper.waiting(folder, stem)) {
          return outcome;
        }
        if (get().notice.kind === "none") {
          set({ notice: { kind: "note", text: "Looking for tiles" } });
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
        set({ source: null, notice: { kind: "error", text: failureSentence(outcome.error, "The tiles cannot be read") } });
        return;
      }
      const answer = tilesAnswer(outcome.result);
      if (answer.tiles === "none") {
        if (keeper.waiting(folder, stem)) {
          set({ source: null, notice: { kind: "note", text: "Preparing the image" } });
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
      set({
        channels: get().channels.length === pyramid.channels ? get().channels : defaultChannels(pyramid.channels),
        meta: sectionMeta({ ...pyramid }),
        source: { pyramid, base: tilesBase(folder, stem, get().image === "detection"), revision: ++revision },
        notice: { kind: "none" },
      });
    }

    async function follow(folder: string, stem: string, asking: number, id: string, done: Promise<InvokeOutcome>): Promise<void> {
      set({ source: null, notice: { kind: "building", id } });
      const outcome = await done;
      const wasStopped = stopped.delete(id);
      if (asking !== asked) {
        return;
      }
      if (!outcome.ok) {
        if (!isSuperseded(outcome)) {
          showFailure(failureSentence(outcome.error, NOT_BUILT));
        } else if (wasStopped) {
          showMissing("Building stopped");
        } else {
          // Not stopped from here: what is on the disk says how the section stands.
          set({ notice: { kind: "none" } });
          await load(folder, stem, asking);
        }
        return;
      }
      const failure = buildFailure(outcome.result, stem);
      if (failure !== null) {
        showFailure(failure);
        return;
      }
      set({ notice: { kind: "none" } });
      await load(folder, stem, asking, true);
    }

    /** The build of the tiles of one section alone that is under way, which is one a user asked for. */
    function underWay(folder: string, stem: string): string | null {
      if (keeper.waiting(folder, stem)) {
        return null;
      }
      const found = jobs.getState().jobs.find((job) => {
        const sections = job.params?.["sections"];
        return isActive(job) && job.method === BUILD && job.params?.["folder"] === folder && Array.isArray(sections) && sections.length === 1 && sections[0] === stem;
      });
      return found?.id ?? null;
    }

    return {
      folder: null,
      stem: null,
      image: "alignment",
      hasDetection: false,
      channels: [],
      meta: "",
      source: null,
      notice: { kind: "none" },
      async open(folder, stem) {
        const asking = ++asked;
        otherChannels = [];
        set({ folder, stem, image: "alignment", hasDetection: false, channels: [], meta: "", source: null, notice: { kind: "none" } });
        listening?.();
        listening = keeper.onSettled((of, settled) => {
          if (!building() && get().folder === of && get().stem === settled) {
            void load(of, settled, asked, true);
          }
        });
        const detection = shell.invoke("view.tiles_status", { folder, sections: [stem] }).then((told) => {
          if (get().folder === folder && get().stem === stem) {
            set({ hasDetection: told.ok && hasDetectionImage(told.result, stem) });
          }
        });
        const running = underWay(folder, stem);
        await Promise.all([detection, running === null ? load(folder, stem, asking) : follow(folder, stem, asking, running, ended(jobs, running))]);
      },
      close() {
        asked += 1;
        listening?.();
        listening = null;
        set({ folder: null, stem: null, source: null });
      },
      showImage(image) {
        const { folder, stem, channels } = get();
        if (folder === null || stem === null || image === get().image) {
          return;
        }
        set({ image, channels: otherChannels });
        otherChannels = channels;
        void load(folder, stem, ++asked, true);
      },
      changeChannel(index, changed) {
        set({ channels: get().channels.map((setting, at) => (at === index ? { ...setting, ...changed } : setting)) });
      },
      build() {
        const { folder, stem } = get();
        if (folder === null || stem === null) {
          return;
        }
        const running = underWay(folder, stem);
        if (running !== null) {
          void follow(folder, stem, asked, running, ended(jobs, running));
          return;
        }
        const started = shell.run(BUILD, { folder, sections: [stem] });
        void follow(folder, stem, asked, started.id, started.done);
      },
      cancelBuild() {
        const { notice } = get();
        if (notice.kind === "building") {
          stopped.add(notice.id);
          jobs.getState().cancel(notice.id);
        }
      },
      tilesReported(report) {
        const { folder, stem } = get();
        if (folder !== null && stem !== null && !building() && report.missing > 0 && !keeper.waiting(folder, stem)) {
          set({ notice: { kind: "missing", text: "Some tiles are missing" } });
        }
      },
    };
  });
}
