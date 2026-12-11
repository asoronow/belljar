import { createStore, type StoreApi } from "zustand/vanilla";

import { isRecord, type ShellApi } from "../../api.mjs";
import { labelPixel } from "../alignment-model.mjs";
import { failureSentence } from "../failure.mjs";
import {
  closed,
  isDirty,
  layersToggled,
  parseLabelEdits,
  parseRegions,
  parseWarning,
  regionLabel,
  regionNamed,
  saveParams,
  toLabels,
  type LabelEdit,
  type LabelEdits,
  type Region,
} from "../label-edits-model.mjs";
import { isSuperseded } from "../section-model.mjs";
import type { Point, Size } from "../viewer-model.mjs";
import type { PointerReport } from "../viewer.mjs";

const NOT_SAVED = "The edits could not be saved";
/** How far the pointer may move between pressing and letting go and still have clicked, on the screen. */
const CLICK_SLACK = 4;
const DOUBLE_CLICK_MS = 400;

/** What an area drawn on a section does to its labels. */
export type EditTool = "erase" | "repaint";

/** The section whose labels are edited. */
export interface EditTarget {
  readonly folder: string;
  readonly stem: string;
  /** The size of the image of the section, which the viewer counts its pixels in. */
  readonly section: Size;
}

/**
 * The edits of the labels of one section: areas drawn on the viewer that are
 * erased from the brain or given to another region, and the layers given to
 * their parents, kept until they are saved.
 */
export interface LabelEditsState {
  readonly target: EditTarget | null;
  /** The edits as the server keeps them; null until it told them. */
  readonly kept: LabelEdits | null;
  /** The edits as they stand on screen, saved or not. */
  readonly edits: readonly LabelEdit[];
  readonly tool: EditTool | null;
  /** The corners of the outline being drawn, in pixels of the label map. */
  readonly corners: readonly Point[];
  /** Whether the next click takes the region under it for the repainting. */
  readonly picking: boolean;
  /** The region a repainted area is given to. */
  readonly region: Region | null;
  /** What is written where the region is chosen. */
  readonly regionText: string;
  /** The regions of the atlas of the project; empty until a repainting asked for them. */
  readonly regions: readonly Region[];
  /** Why the edits could not be saved; null when they were, or were changed since. */
  readonly failure: string | null;
  /** What the server told of a save that kept the edits; null when it told nothing, or they were changed since. */
  readonly warning: string | null;
  readonly saving: boolean;
  /** Counts the outlines that could not be closed for want of a region, which the user is then asked for. */
  readonly regionAsked: number;
  /** Edit the section the viewer shows, or none. What was not saved of another is let go. */
  show(target: EditTarget | null): void;
  /** Take up a tool, or put down the one in hand. */
  choose(tool: EditTool): void;
  /** Start or stop taking the region for a repainting from the next click. */
  togglePicking(): void;
  /** Take what was written where the region is chosen. */
  nameRegion(text: string): void;
  /** Tell the region the pointer was last answered to be on. */
  pointedAt(id: number | null): void;
  /**
   * Take a report of the pointer over the section: a press let go where it
   * was made is a click, which adds a corner, and a second one at once closes
   * the outline.
   *
   * @param scale - How many pixels of the screen one pixel of the section takes.
   */
  pointer(report: PointerReport, scale: number): void;
  /** Close the outline being drawn into an edit. */
  close(): void;
  /**
   * Give every cortical layer of the section to its parent region, or take
   * that edit away when the edits hold it. The region chosen for a repainting
   * is let go when the edit is added: it may be a layer.
   */
  toggleLayers(): void;
  /** Let go of the outline being drawn, or of the tool when none is. */
  escape(): void;
  /** Take the last edit away. */
  undo(): void;
  /** Go back to the edits as they were saved. */
  revert(): void;
  /** Take one edit away, by its place among the edits on screen. */
  remove(index: number): void;
  /** Save the edits; whether they were saved. */
  save(): Promise<boolean>;
}

/** The store of the edits of the labels of the section in the viewer. */
export type LabelEditsStore = StoreApi<LabelEditsState>;

/** Whether the edits on screen differ from the saved ones. */
export function editsDirty(state: Pick<LabelEditsState, "kept" | "edits">): boolean {
  return state.kept !== null && isDirty(state.kept.edits, state.edits);
}

/** The one thing to tell of the edits: why they could not be saved, or that they are unsaved. */
export function editsNotice(state: Pick<LabelEditsState, "kept" | "edits" | "failure">): { readonly kind: "warning" | "error"; readonly text: string } | null {
  if (state.failure !== null) {
    return { kind: "error", text: state.failure };
  }
  return editsDirty(state) ? { kind: "warning", text: "Unsaved changes" } : null;
}

/** Make the store of the edits of the labels of a section. */
export function createLabelEditsStore(shell: Pick<ShellApi, "invoke">): LabelEditsStore {
  // An answer for a section shown earlier is not taken.
  let asked = 0;
  let hovered: number | null = null;
  let regionsOf: string | null = null;
  let pressed: Point | null = null;
  let lastClick: { readonly at: Point; readonly time: number } | null = null;

  return createStore<LabelEditsState>()((set, get) => {
    function change(edits: readonly LabelEdit[]): void {
      set({ edits, failure: null, warning: null });
    }

    function setRegion(id: number | null): void {
      const found = id === null ? null : (get().regions.find((entry) => entry.id === id) ?? null);
      if (found !== null) {
        set({ region: found, regionText: regionLabel(found) });
      }
    }

    async function loadRegions(folder: string): Promise<void> {
      if (regionsOf === folder) {
        return;
      }
      regionsOf = folder;
      set({ regions: [] });
      const outcome = await shell.invoke("view.regions", { project: folder });
      const read = outcome.ok ? parseRegions(outcome.result) : null;
      if (regionsOf !== folder) {
        return;
      }
      if (read === null) {
        regionsOf = null;
        return;
      }
      set({ regions: read });
      setRegion(hovered);
    }

    async function pickAt(at: Point): Promise<void> {
      const { target, kept } = get();
      if (target === null || kept === null) {
        return;
      }
      const mine = asked;
      const pixel = labelPixel(at, target.section, kept.size);
      const outcome = await shell.invoke("view.label_at", { project: target.folder, section: target.stem, x: pixel.x, y: pixel.y });
      if (mine !== asked || !outcome.ok || !isRecord(outcome.result)) {
        return;
      }
      const id = outcome.result["id"];
      if (typeof id === "number" && id > 0) {
        setRegion(id);
        set({ picking: false });
      }
    }

    function close(): void {
      const { tool, kept, region, corners, edits } = get();
      if (tool === null || kept === null) {
        return;
      }
      if (tool === "repaint" && region === null && corners.length >= 3) {
        set({ regionAsked: get().regionAsked + 1 });
        return;
      }
      const edit = edits.length < kept.editsLimit ? closed(tool, corners, region, kept.verticesLimit) : null;
      if (edit !== null) {
        set({ corners: [] });
        change([...edits, edit]);
      }
    }

    function click(at: Point, scale: number): void {
      const { target, kept, tool, saving, picking, corners } = get();
      if (target === null || kept === null || tool === null || saving) {
        return;
      }
      if (picking) {
        void pickAt(at);
        return;
      }
      const time = Date.now();
      const again = lastClick !== null && time - lastClick.time < DOUBLE_CLICK_MS && Math.hypot(at.x - lastClick.at.x, at.y - lastClick.at.y) * scale <= CLICK_SLACK * 2;
      lastClick = { at, time };
      if (again) {
        close();
        return;
      }
      if (corners.length < kept.verticesLimit) {
        set({ corners: [...corners, toLabels(at, target.section, kept.size)] });
      }
    }

    async function load(wanted: EditTarget): Promise<void> {
      const mine = asked;
      const outcome = await shell.invoke("review.labels.get", { project: wanted.folder, section: wanted.stem });
      if (mine !== asked) {
        return;
      }
      if (!outcome.ok && isSuperseded(outcome)) {
        void load(wanted);
        return;
      }
      const kept = outcome.ok ? parseLabelEdits(outcome.result) : null;
      const edits = kept?.edits ?? [];
      if (edits.some((edit) => edit.kind === "repaint")) {
        void loadRegions(wanted.folder);
      }
      set({ kept, edits });
    }

    return {
      target: null,
      kept: null,
      edits: [],
      tool: null,
      corners: [],
      picking: false,
      region: null,
      regionText: "",
      regions: [],
      failure: null,
      warning: null,
      saving: false,
      regionAsked: 0,
      show(target) {
        asked += 1;
        set({ target, kept: null, edits: [], tool: null, corners: [], picking: false, failure: null, warning: null, saving: false });
        if (target !== null) {
          void load(target);
        }
      },
      choose(chosen) {
        const tool = get().tool === chosen ? null : chosen;
        set({ tool, corners: [], picking: false });
        const { target } = get();
        if (tool === "repaint" && target !== null) {
          // The region the pointer was on is where a repainting most often starts from.
          if (get().region === null) {
            setRegion(hovered);
          }
          void loadRegions(target.folder);
        }
      },
      togglePicking() {
        set({ picking: !get().picking });
      },
      nameRegion(text) {
        set({ regionText: text, region: regionNamed(get().regions, text) });
      },
      pointedAt(id) {
        hovered = id;
      },
      pointer(report, scale) {
        if (report.type === "down") {
          pressed = { x: report.x, y: report.y };
        } else if (report.type === "up" && pressed !== null) {
          const moved = Math.hypot(report.x - pressed.x, report.y - pressed.y) * scale;
          pressed = null;
          if (moved <= CLICK_SLACK && report.pixel !== null) {
            click({ x: report.x, y: report.y }, scale);
          }
        } else if (report.type === "leave") {
          pressed = null;
        }
      },
      close,
      toggleLayers() {
        const { kept, edits, saving } = get();
        const toggled = layersToggled(edits);
        if (kept === null || saving || toggled.length > kept.editsLimit) {
          return;
        }
        if (toggled.length > edits.length) {
          set({ region: null, regionText: "", picking: false });
        }
        change(toggled);
      },
      escape() {
        if (get().corners.length > 0) {
          set({ corners: [] });
        } else {
          set({ tool: null, picking: false });
        }
      },
      undo() {
        change(get().edits.slice(0, -1));
      },
      revert() {
        change(get().kept?.edits ?? []);
      },
      remove(index) {
        change(get().edits.filter((_edit, at) => at !== index));
      },
      async save() {
        const { target, kept, saving, edits } = get();
        if (target === null || kept === null || saving || !editsDirty(get())) {
          return false;
        }
        const mine = asked;
        set({ saving: true });
        const outcome = await shell.invoke("review.labels.set", saveParams(target.folder, target.stem, edits));
        if (mine !== asked) {
          return false;
        }
        const read = outcome.ok ? parseLabelEdits(outcome.result) : null;
        if (read === null) {
          set({ saving: false, failure: outcome.ok ? NOT_SAVED : failureSentence(outcome.error, NOT_SAVED) });
          return false;
        }
        set({ saving: false, kept: read, edits: read.edits, failure: null, warning: outcome.ok ? parseWarning(outcome.result) : null });
        return true;
      },
    };
  });
}
