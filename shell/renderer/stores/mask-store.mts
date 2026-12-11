import { createStore, type StoreApi } from "zustand/vanilla";

import type { ShellApi } from "../../api.mjs";
import { failureSentence } from "../failure.mjs";
import { BRUSH, NO_STROKES, begun, extended, isFull, parseMask, strokesParam, undone, type MaskLimits, type MaskPoint, type Stroke } from "../mask-model.mjs";

const NOT_READ = "The mask could not be read";
const NOT_SAVED = "The mask could not be saved";

/** The mask of each section whose mask was read, by the name of the section. */
export type Masks = Readonly<Record<string, readonly Stroke[]>>;

/** The masks painted on the atlas slices of the sections of one project, and the brush they are painted with. */
export interface MaskState {
  /** The folder of the project whose masks are held; null while none is. */
  readonly folder: string | null;
  /** The masks as the server keeps them. */
  readonly saved: Masks;
  /** The masks as they stand on screen, with the strokes that are not saved. */
  readonly now: Masks;
  /** How much a mask may hold; null until the server told. */
  readonly limits: MaskLimits | null;
  /** Whether the pointer paints on the slice. */
  readonly tool: boolean;
  /** The radius of the brush, in micrometres. */
  readonly brushUm: number;
  readonly saving: boolean;
  /** Why the masks could not be read or saved, in a sentence; null when they could. */
  readonly failure: string | null;
  /** Hold the masks of a project; none is read until its section is shown. */
  open(folder: string): void;
  /** Read the mask of a section of the project, unless it is held or being read. */
  show(section: string): Promise<void>;
  /** Let go of the masks: answers still under way are dropped. */
  close(): void;
  /** Have the pointer paint on the slice, or not. */
  setTool(on: boolean): void;
  /** Take another brush, of a radius within what is offered. */
  setBrush(radiusUm: number): void;
  /** Begin a stroke on the slice of a section; nothing is saved by it. */
  begin(section: string, point: MaskPoint): void;
  /** Draw the stroke begun last on to a point. */
  extend(section: string, point: MaskPoint): void;
  /** Take the last stroke off the mask of a section. */
  undo(section: string): void;
  /** Take every stroke off the mask of a section. */
  clear(section: string): void;
  /** Write every mask that was changed into the project. */
  save(): Promise<void>;
}

/** The store of the masks of the review of positions. */
export type MaskStore = StoreApi<MaskState>;

/** The mask of a section among those given; the empty one for a section that has none. */
export function maskOf(masks: Masks, section: string): readonly Stroke[] {
  return masks[section] ?? NO_STROKES;
}

function sameStroke(one: Stroke, other: Stroke | undefined): boolean {
  return (
    one === other ||
    (other !== undefined &&
      one.radiusUm === other.radiusUm &&
      one.points.length === other.points.length &&
      one.points.every(([x, y], index) => x === other.points[index]?.[0] && y === other.points[index]?.[1]))
  );
}

function same(one: readonly Stroke[], other: readonly Stroke[]): boolean {
  return one === other || (one.length === other.length && one.every((stroke, index) => sameStroke(stroke, other[index])));
}

/** Whether the mask of a section has other strokes on screen than the saved one. */
export function isMaskUnsaved(state: Pick<MaskState, "saved" | "now">, section: string): boolean {
  return !same(maskOf(state.now, section), maskOf(state.saved, section));
}

/** The sections whose mask on screen has other strokes than the saved one. */
export function unsavedMasks(state: Pick<MaskState, "saved" | "now">): readonly string[] {
  return Object.keys(state.now).filter((section) => isMaskUnsaved(state, section));
}

/** Whether the mask of a section takes no further stroke, as far as is known. */
export function isMaskFull(state: Pick<MaskState, "now" | "limits">, section: string): boolean {
  return state.limits !== null && isFull(maskOf(state.now, section), state.limits);
}

const CLOSED = { folder: null, saved: {}, now: {}, limits: null, tool: false, saving: false, failure: null } as const;

/**
 * Make the store of the masks of the review of positions.
 *
 * @remarks An answer for a project opened earlier, or after the masks were
 * let go of, is never taken.
 */
export function createMaskStore(shell: Pick<ShellApi, "invoke">): MaskStore {
  let asked = 0;
  const reading = new Set<string>();

  return createStore<MaskState>()((set, get) => {
    function change(section: string, changed: (strokes: readonly Stroke[], limits: MaskLimits) => readonly Stroke[]): void {
      const { now, limits, saving } = get();
      // A mask that was not read is not painted on: its saved strokes would be lost.
      if (limits === null || saving || !(section in now)) {
        return;
      }
      const before = maskOf(now, section);
      const after = changed(before, limits);
      if (after !== before) {
        set({ now: { ...now, [section]: after }, failure: null });
      }
    }

    return {
      ...CLOSED,
      brushUm: BRUSH.start,
      open(folder) {
        asked += 1;
        reading.clear();
        set({ ...CLOSED, folder });
      },
      async show(section) {
        const { folder, now } = get();
        if (folder === null || section in now || reading.has(section)) {
          return;
        }
        const asking = asked;
        reading.add(section);
        const outcome = await shell.invoke("review.mask.get", { project: folder, section });
        if (asking !== asked) {
          return;
        }
        reading.delete(section);
        const mask = outcome.ok ? parseMask(outcome.result) : null;
        if (mask === null) {
          set({ failure: outcome.ok ? NOT_READ : failureSentence(outcome.error, NOT_READ) });
          return;
        }
        set({ saved: { ...get().saved, [section]: mask.strokes }, now: { ...get().now, [section]: mask.strokes }, limits: mask.limits });
      },
      close() {
        asked += 1;
        reading.clear();
        set(CLOSED);
      },
      setTool(on) {
        set({ tool: on });
      },
      setBrush(radiusUm) {
        set({ brushUm: Math.min(Math.max(radiusUm, BRUSH.least), BRUSH.most) });
      },
      begin(section, point) {
        const radiusUm = get().brushUm;
        change(section, (strokes, limits) => begun(strokes, limits, radiusUm, point));
      },
      extend(section, point) {
        change(section, (strokes, limits) => extended(strokes, limits, point));
      },
      undo(section) {
        change(section, undone);
      },
      clear(section) {
        change(section, () => NO_STROKES);
      },
      async save() {
        const { folder, saving } = get();
        if (folder === null || saving) {
          return;
        }
        const asking = asked;
        set({ saving: true });
        for (const section of unsavedMasks(get())) {
          const outcome = await shell.invoke("review.mask.set", { project: folder, section, strokes: strokesParam(maskOf(get().now, section)) });
          if (asking !== asked) {
            return;
          }
          const mask = outcome.ok ? parseMask(outcome.result) : null;
          if (mask === null) {
            set({ saving: false, failure: outcome.ok ? NOT_SAVED : failureSentence(outcome.error, NOT_SAVED) });
            return;
          }
          set({ saved: { ...get().saved, [section]: mask.strokes }, now: { ...get().now, [section]: mask.strokes } });
        }
        set({ saving: false, failure: null });
      },
    };
  });
}
