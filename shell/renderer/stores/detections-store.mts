import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi, Unsubscribe } from "../../api.mjs";
import { detectedNeighbour, parseDetectedSections, parseDetections, type DetectedSection, type Detections } from "../detections-model.mjs";
import { failureSentence } from "../failure.mjs";
import { NOTHING_DUE, parseStatus } from "../projects-model.mjs";
import { tilesAnswer } from "../section-model.mjs";
import type { TileKeeper } from "../tile-keeper.mjs";
import type { Pyramid } from "../viewer-model.mjs";

const NOT_READ = "The project could not be read";
const DETECTIONS_NOT_READ = "The detections could not be read";

/** The detection image the viewer shows, by its tiles. */
export interface DetectionsShown {
  readonly stem: string;
  readonly pyramid: Pyramid;
  /** Counts the showings, so that tiles built again are not taken for the ones before. */
  readonly revision: number;
}

/** The review of the detections of one project. */
export interface DetectionsState {
  /** The project under review; null before it is opened and once the review was left. */
  readonly folder: string | null;
  /** The sections that have a detection image. */
  readonly sections: readonly DetectedSection[];
  /** The section chosen for the viewer. */
  readonly selected: string | null;
  /** What the viewer shows; null while the chosen section has no tiles to show. */
  readonly shown: DetectionsShown | null;
  /** The cells of the chosen section; null until the server told them. */
  readonly detections: Detections | null;
  /** Which of the channels with detections is shown, by its place among them. */
  readonly channel: number;
  /** Why the chosen section is not shown: its tiles are on their way, or there are none. */
  readonly lacking: "preparing" | "missing" | null;
  /** Something that went wrong or stands in the way, to tell until the next section is shown. */
  readonly problem: { readonly kind: "warning" | "error"; readonly text: string } | null;
  /** Read the sections of a project and show the first that has detections. */
  open(folder: string): Promise<void>;
  /** Leave the review: answers still on their way are not taken. */
  close(): void;
  /** Show a section in the viewer with its cells. */
  select(stem: string): Promise<void>;
  /** Show the detected section before or after the chosen one. */
  step(by: -1 | 1): void;
  /** Show the cells of another of the channels with detections. */
  showChannel(channel: number): void;
  /** Build the tiles of the chosen section and show it once they are there. */
  buildTiles(): void;
}

/** The store of the review of detections. */
export type DetectionsStore = StoreApi<DetectionsState>;

/**
 * Make the store of the review of detections.
 *
 * @param keeper - What sees that the sections have tiles, and tells when they do.
 */
export function createDetectionsStore(
  shell: Pick<ShellApi, "invoke" | "run">,
  keeper: Pick<TileKeeper, "keep" | "waiting" | "onChange" | "onSettled">,
): DetectionsStore {
  // An answer for a project or a section asked for earlier, or after the review was left, is not taken.
  let asked = 0;
  let revision = 0;
  let listening: Unsubscribe[] = [];

  return createStore<DetectionsState>()((set, get) => {
    async function select(stem: string): Promise<void> {
      const at = get().folder;
      if (at === null) {
        return;
      }
      const mine = ++asked;
      set({ selected: stem, detections: null, problem: null });
      const [tiles, told] = await Promise.all([
        shell.invoke("shell.tileMeta", { folder: at, stem, detection: true }),
        shell.invoke("review.detections.get", { project: at, section: stem }),
      ]);
      if (mine !== asked) {
        return;
      }
      const detections = told.ok ? parseDetections(told.result) : null;
      if (detections === null) {
        set({ shown: null, lacking: null, problem: { kind: "error", text: told.ok ? DETECTIONS_NOT_READ : failureSentence(told.error, DETECTIONS_NOT_READ) } });
        return;
      }
      set({ detections, channel: get().channel < detections.channels.length ? get().channel : 0 });
      const answer = tiles.ok ? tilesAnswer(tiles.result) : null;
      if (answer === null || answer.tiles !== "ready") {
        set({ shown: null, lacking: keeper.waiting(at, stem) ? "preparing" : "missing" });
        return;
      }
      set({ shown: { stem, pyramid: answer.pyramid, revision: ++revision }, lacking: null });
    }

    /** Show the chosen section again once its tiles are there, or are known to be on their way. */
    function showAgain(of: string, stem: string | null): void {
      const { folder, selected, shown, lacking } = get();
      if (of === folder && selected !== null && shown === null && lacking !== null && (stem === null || stem === selected)) {
        void select(selected);
      }
    }

    return {
      folder: null,
      sections: [],
      selected: null,
      shown: null,
      detections: null,
      channel: 0,
      lacking: null,
      problem: null,
      async open(at) {
        const mine = ++asked;
        set({ folder: at, sections: [], selected: null, shown: null, detections: null, channel: 0, lacking: null, problem: null });
        for (const stop of listening) {
          stop();
        }
        listening = [
          keeper.onSettled(showAgain),
          keeper.onChange((of) => {
            showAgain(of, null);
          }),
        ];
        void keeper.keep(at);
        const [opened, counted] = await Promise.all([shell.invoke("project.open", { folder: at }), shell.invoke("project.status", { folder: at })]);
        if (mine !== asked) {
          return;
        }
        if (!opened.ok) {
          set({ problem: { kind: "error", text: failureSentence(opened.error, NOT_READ) } });
          return;
        }
        const status = counted.ok ? parseStatus(counted.result) : null;
        const sections = parseDetectedSections(opened.result, status?.due ?? NOTHING_DUE);
        set({ sections });
        const first = sections.find((section) => section.detected);
        if (first === undefined) {
          set({ problem: { kind: "warning", text: "No section has detections yet" } });
          return;
        }
        await select(first.stem);
      },
      close() {
        asked += 1;
        for (const stop of listening) {
          stop();
        }
        listening = [];
        set({ folder: null, shown: null, detections: null });
      },
      select,
      step(by) {
        const { sections, selected } = get();
        const to = detectedNeighbour(sections, selected, by);
        if (to !== null && to !== selected) {
          void select(to);
        }
      },
      showChannel(channel) {
        set({ channel });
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
    };
  });
}
