import { createStore, type StoreApi } from "zustand/vanilla";

import { isRecord, type ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import {
  acceptParams,
  isDirty,
  isUnaccepted,
  nextUnaccepted,
  parsePositions,
  sliceParams,
  withAp,
  type KeyMove,
  type Positions,
} from "../positions-model.mjs";
import { isSuperseded } from "../section-model.mjs";

const NOT_READ = "The positions could not be read";
const NOT_SAVED = "The positions could not be saved";
const NO_ATLAS = "The atlas cannot be shown";
/** A drag of a slider asks for one slice when it rests, not one for each step of it. */
const SLICE_DELAY_MS = 120;

/** The plane of the atlas a section is cut at, as the server drew it: two PNG images in base64. */
export interface AtlasSlice {
  readonly referencePng: string;
  /** The outlines of the regions; null when the server sent none. */
  readonly outlinesPng: string | null;
}

/** The review of the positions of one project: what is saved, what is on screen, and the plane shown beside it. */
export interface PositionsState {
  /** The folder of the project under review; null while none is. */
  readonly folder: string | null;
  /** The positions as the server holds them; null until it told them. */
  readonly saved: Positions | null;
  /** The positions as they stand on screen, with the changes that are not saved. */
  readonly now: Positions | null;
  /** The index of the section shown. */
  readonly selected: number;
  readonly saving: boolean;
  /** Why something could not be read, saved or shown, in a sentence; null when all could. */
  readonly failure: string | null;
  /** Whether the way back was tried with changes that are not saved. */
  readonly leaving: boolean;
  /** The plane of the section shown, as last drawn by the server. */
  readonly slice: AtlasSlice | null;
  /** Begin the review of the project of a folder. */
  open(folder: string): Promise<void>;
  /** End the review: answers still under way are dropped. */
  close(): void;
  /** Show another section. */
  select(index: number): void;
  /** Change the positions on screen; nothing is saved by it. */
  edit(change: (positions: Positions, selected: number) => Positions): void;
  /**
   * Accept one section as it stands, or every section when none is named,
   * which saves whatever was changed with it. `moveOn` then shows the next
   * section that is not accepted.
   */
  accept(index: number | null, moveOn: boolean): Promise<void>;
  /** Do what a key asks for. */
  move(move: KeyMove): void;
  /** Take note that the way back was tried. */
  holdLeave(): void;
}

/** The store of the review of positions. */
export type PositionsStore = StoreApi<PositionsState>;

/** Whether the positions on screen differ from the saved ones. */
export function isUnsaved(state: Pick<PositionsState, "saved" | "now">): boolean {
  return state.saved !== null && state.now !== null && isDirty(state.saved, state.now);
}

const CLOSED = { folder: null, saved: null, now: null, selected: 0, saving: false, failure: null, leaving: false, slice: null } as const;

/**
 * Make the store of the review of positions.
 *
 * @remarks An answer for a project or a plane asked for earlier, or after the
 * review ended, is never shown: only the newest request of each kind is kept.
 */
export function createPositionsStore(shell: Pick<ShellApi, "invoke">): PositionsStore {
  let asked = 0;
  let sliceAsked = 0;
  let sliceTimer: ReturnType<typeof setTimeout> | null = null;

  return createStore<PositionsState>()((set, get) => {
    async function askSlice(): Promise<void> {
      const { now, selected } = get();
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
      const reference = outcome.ok && isRecord(outcome.result) ? outcome.result["reference_png"] : null;
      if (!outcome.ok || !isRecord(outcome.result)) {
        set({ failure: outcome.ok ? NO_ATLAS : failureSentence(outcome.error, NO_ATLAS) });
      } else if (typeof reference === "string") {
        const outlines = outcome.result["outlines_png"];
        set({ slice: { referencePng: reference, outlinesPng: typeof outlines === "string" ? outlines : null } });
      }
    }

    function stopSliceTimer(): void {
      if (sliceTimer !== null) {
        clearTimeout(sliceTimer);
        sliceTimer = null;
      }
    }

    function sliceNow(): void {
      stopSliceTimer();
      void askSlice();
    }

    function sliceSoon(): void {
      stopSliceTimer();
      sliceTimer = setTimeout(sliceNow, SLICE_DELAY_MS);
    }

    function select(index: number): void {
      const { now, selected } = get();
      if (now === null || index < 0 || index >= now.sections.length || index === selected) {
        return;
      }
      set({ selected: index });
      sliceNow();
    }

    function edit(change: (positions: Positions, selected: number) => Positions): void {
      const { saved, now, selected, saving, leaving } = get();
      if (saved === null || now === null || saving) {
        return;
      }
      const changed = change(now, selected);
      set({ now: changed, failure: null, leaving: leaving && isDirty(saved, changed) });
      sliceSoon();
    }

    async function accept(index: number | null, moveOn: boolean): Promise<void> {
      const { folder, saved, now, saving } = get();
      if (folder === null || saved === null || now === null || saving) {
        return;
      }
      const asking = asked;
      set({ saving: true });
      const outcome = await shell.invoke("review.positions.set", acceptParams(folder, saved, now, index));
      if (asking !== asked) {
        return;
      }
      const answered = outcome.ok ? parsePositions(outcome.result) : null;
      if (answered === null) {
        set({ saving: false, failure: outcome.ok ? NOT_SAVED : failureSentence(outcome.error, NOT_SAVED) });
        return;
      }
      set({ saving: false, failure: null, leaving: false, saved: answered, now: answered });
      if (moveOn) {
        select(nextUnaccepted(answered, get().selected));
      }
    }

    return {
      ...CLOSED,
      select,
      edit,
      accept,
      async open(folder) {
        const asking = ++asked;
        sliceAsked += 1;
        stopSliceTimer();
        set({ ...CLOSED, folder });
        const outcome = await shell.invoke("review.positions.get", { folder });
        if (asking !== asked) {
          return;
        }
        const answered = outcome.ok ? parsePositions(outcome.result) : null;
        if (answered === null || answered.sections.length === 0) {
          set({ failure: outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ) });
          return;
        }
        set({ saved: answered, now: answered });
        sliceNow();
      },
      close() {
        asked += 1;
        sliceAsked += 1;
        stopSliceTimer();
        set(CLOSED);
      },
      move(move) {
        const { saved, now, selected } = get();
        if (saved === null || now === null) {
          return;
        }
        if ("accept" in move) {
          if (isUnaccepted(saved, now, selected)) {
            void accept(selected, true);
          } else {
            select(nextUnaccepted(now, selected));
          }
        } else if ("section" in move) {
          select(selected + move.section);
        } else {
          const position = now.sections[selected];
          if (position !== undefined) {
            edit((positions, at) => withAp(positions, at, position.ap + move.ap));
          }
        }
      },
      holdLeave() {
        if (isUnsaved(get())) {
          set({ leaving: true });
        }
      },
    };
  });
}
