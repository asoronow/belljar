import { createStore, type StoreApi } from "zustand/vanilla";

import { isRecord, type ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import { strokesParam, type Stroke } from "../mask-model.mjs";
import {
  acceptParams,
  isDirty,
  isUnaccepted,
  nextUnaccepted,
  parsePositions,
  parseRepredicted,
  parseSpacing,
  predictRefusal,
  sliceParams,
  withAp,
  type KeyMove,
  type Positions,
} from "../positions-model.mjs";
import { isSuperseded } from "../section-model.mjs";
import { createMaskStore, maskOf, unsavedMasks, type MaskStore } from "./mask-store.mjs";

const NOT_READ = "The positions could not be read";
const NOT_SAVED = "The positions could not be saved";
const NO_ATLAS = "The atlas cannot be shown";
const NOT_PREDICTED = "The positions could not be predicted";
const SPACING_NOT_SAVED = "The section spacing could not be saved";
/** A drag of a slider asks for one slice when it rests, not one for each step of it. */
const SLICE_DELAY_MS = 120;

/** The plane of the atlas a section is cut at, as the server drew it: PNG images in base64, all of one size. */
export interface AtlasSlice {
  readonly referencePng: string;
  /** The outlines of the regions; null when the server sent none. */
  readonly outlinesPng: string | null;
  /** What the mask of the section erases of the slice; null for a section without a mask. */
  readonly maskPng: string | null;
  /** The mask the slice was drawn for. */
  readonly mask: readonly Stroke[];
  /** The size of one pixel of the images, in micrometres; null when the server did not tell. */
  readonly pixelUm: number | null;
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
  /** The distance from one section to the next in micrometres, as the project states it; null when it states none. */
  readonly spacing: number | null;
  /** How many sections the last prediction moved; null once anything was changed since. */
  readonly moved: number | null;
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
  /** State the distance between sections in the project, or that it has none; whether it was written. */
  saveSpacing(spacing: number | null): Promise<boolean>;
  /**
   * Move every section that is not accepted onto the trend of the accepted
   * ones; whether the server did. Refused while a change is not saved or
   * fewer than two sections are accepted.
   */
  predict(): Promise<boolean>;
}

/** The store of the review of positions, with the store of the masks painted in it. */
export type PositionsStore = StoreApi<PositionsState> & { readonly mask: MaskStore };

/** Whether the positions on screen differ from the saved ones. */
export function isUnsaved(state: Pick<PositionsState, "saved" | "now">): boolean {
  return state.saved !== null && state.now !== null && isDirty(state.saved, state.now);
}

const CLOSED = { folder: null, saved: null, now: null, selected: 0, saving: false, failure: null, leaving: false, slice: null, spacing: null, moved: null } as const;

/**
 * Make the store of the review of positions.
 *
 * @remarks An answer for a project or a plane asked for earlier, or after the
 * review ended, is never shown: only the newest request of each kind is kept.
 * The plane is asked for with the mask of its section as it stands on screen,
 * and again whenever that mask changes. The mask of a section is read when
 * the section is first shown.
 */
export function createPositionsStore(shell: Pick<ShellApi, "invoke">, mask: MaskStore = createMaskStore(shell)): PositionsStore {
  let asked = 0;
  let sliceAsked = 0;
  let sliceTimer: ReturnType<typeof setTimeout> | null = null;

  const store = createStore<PositionsState>()((set, get) => {
    async function askSlice(): Promise<void> {
      const { now, selected } = get();
      const position = now?.sections[selected];
      if (position === undefined) {
        return;
      }
      const asking = ++sliceAsked;
      const strokes = maskOf(mask.getState().now, position.section);
      const outcome = await shell.invoke("view.atlas_slice", { ...sliceParams(position), ...(strokes.length === 0 ? {} : { mask: strokesParam(strokes) }) });
      // One asked for since takes the place of this one at the server too, which then answers this as superseded.
      if (asking !== sliceAsked || isSuperseded(outcome)) {
        return;
      }
      const reference = outcome.ok && isRecord(outcome.result) ? outcome.result["reference_png"] : null;
      if (!outcome.ok || !isRecord(outcome.result)) {
        set({ failure: outcome.ok ? NO_ATLAS : failureSentence(outcome.error, NO_ATLAS) });
      } else if (typeof reference === "string") {
        const { outlines_png: outlines, mask_png: erased, pixel_um: pixelUm } = outcome.result;
        set({
          slice: {
            referencePng: reference,
            outlinesPng: typeof outlines === "string" ? outlines : null,
            maskPng: typeof erased === "string" ? erased : null,
            mask: strokes,
            pixelUm: typeof pixelUm === "number" && pixelUm > 0 ? pixelUm : null,
          },
        });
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

    function showMask(): void {
      const { now, selected } = get();
      const section = now?.sections[selected]?.section;
      if (section !== undefined) {
        void mask.getState().show(section);
      }
    }

    function select(index: number): void {
      const { now, selected } = get();
      if (now === null || index < 0 || index >= now.sections.length || index === selected) {
        return;
      }
      set({ selected: index });
      sliceNow();
      showMask();
    }

    function edit(change: (positions: Positions, selected: number) => Positions): void {
      const { saved, now, selected, saving, leaving } = get();
      if (saved === null || now === null || saving) {
        return;
      }
      const changed = change(now, selected);
      set({ now: changed, failure: null, moved: null, leaving: leaving && isDirty(saved, changed) });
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
      set({ saving: false, failure: null, leaving: false, moved: null, saved: answered, now: answered });
      if (moveOn) {
        select(nextUnaccepted(answered, get().selected));
      }
    }

    mask.subscribe((state, before) => {
      const { now, selected, leaving } = get();
      const section = now?.sections[selected]?.section;
      if (section !== undefined && maskOf(state.now, section) !== maskOf(before.now, section)) {
        sliceSoon();
      }
      if (leaving && !isUnsaved(get()) && unsavedMasks(state).length === 0) {
        set({ leaving: false });
      }
    });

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
        mask.getState().open(folder);
        showMask();
        const project = await shell.invoke("project.open", { folder, sections: false });
        if (asking === asked && project.ok) {
          set({ spacing: parseSpacing(project.result) });
        }
      },
      close() {
        asked += 1;
        sliceAsked += 1;
        stopSliceTimer();
        set(CLOSED);
        mask.getState().close();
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
        if (isUnsaved(get()) || unsavedMasks(mask.getState()).length > 0) {
          set({ leaving: true });
        }
      },
      async saveSpacing(spacing) {
        const { folder } = get();
        if (folder === null) {
          return false;
        }
        const asking = asked;
        const outcome = await shell.invoke("project.set_settings", { folder, settings: { section_spacing_um: spacing } });
        if (asking !== asked) {
          return false;
        }
        set(outcome.ok ? { spacing, failure: null } : { failure: failureSentence(outcome.error, SPACING_NOT_SAVED) });
        return outcome.ok;
      },
      async predict() {
        const { folder, saved, now, saving } = get();
        if (folder === null || saved === null || now === null || saving || predictRefusal(saved, now) !== null) {
          return false;
        }
        const asking = asked;
        set({ saving: true });
        const outcome = await shell.invoke("review.positions.repredict", { folder });
        if (asking !== asked) {
          return false;
        }
        const answered = outcome.ok ? parsePositions(outcome.result) : null;
        if (answered === null) {
          set({ saving: false, failure: outcome.ok ? NOT_PREDICTED : failureSentence(outcome.error, NOT_PREDICTED) });
          return false;
        }
        set({ saving: false, failure: null, saved: answered, now: answered, moved: outcome.ok ? parseRepredicted(outcome.result) : null });
        sliceNow();
        return true;
      },
    };
  });

  return Object.assign(store, { mask });
}
