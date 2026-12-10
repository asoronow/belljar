import type { ShellApi } from "../api.mjs";
import { labelPixel } from "./alignment-model.mjs";
import { button } from "./components.mjs";
import { el, icon } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import { isRecord } from "./json.mjs";
import {
  closed,
  editText,
  isDirty,
  parseLabelEdits,
  parseRegions,
  regionLabel,
  regionNamed,
  saveParams,
  toLabels,
  type LabelEdit,
  type LabelEdits,
  type Region,
} from "./label-edits-model.mjs";
import { isSuperseded } from "./section-model.mjs";
import { affineOnto, type Point, type Size } from "./viewer-model.mjs";
import type { Viewer } from "./viewer.mjs";

const OVERLAY = "edits";
const NOT_SAVED = "The edits could not be saved";
/** The longer side of the picture the edits are drawn in. */
const DRAWN_SIDE = 2048;
/** How far the pointer may move between pressing and letting go and still have clicked, on the screen. */
const CLICK_SLACK = 4;
const DOUBLE_CLICK_MS = 400;
const ERASED = "#f07a62";
const REPAINTED = "#f0a83a";
const DRAWING = "#ece2cc";

type Tool = "erase" | "repaint";

export interface EditTarget {
  readonly folder: string;
  readonly stem: string;
  /** The size of the image of the section, which the viewer counts its pixels in. */
  readonly section: Size;
}

export interface LabelEditorOptions {
  /** Told when the edits were saved, and the labels are to be read anew. */
  saved(): void;
  /** Told when what `notice` answers may have changed. */
  changed(): void;
}

export interface LabelEditor {
  /** The tools and the edits of the section, for the bar above the viewer. */
  readonly bar: HTMLElement;
  readonly save: HTMLButtonElement;
  /** Edit the section the viewer shows, or none. What was not saved of another is let go. */
  show(target: EditTarget | null): void;
  isDirty(): boolean;
  /** The one thing to tell of the edits: that they are unsaved, or why they could not be saved. */
  notice(): { readonly tone: "warn" | "fail"; readonly text: string } | null;
  /** Tell the editor the region the pointer was last answered to be on. */
  pointedAt(id: number | null): void;
}

/**
 * The edits of the labels of a section: areas drawn on the viewer that are
 * erased from the brain or given to another region, kept until they are
 * saved.
 */
export function createLabelEditor(shell: ShellApi, viewer: Viewer, options: LabelEditorOptions): LabelEditor {
  let asked = 0;
  let target: EditTarget | null = null;
  let kept: LabelEdits | null = null;
  let now: readonly LabelEdit[] = [];
  let tool: Tool | null = null;
  let corners: Point[] = [];
  let picking = false;
  let region: Region | null = null;
  let hovered: number | null = null;
  let regions: readonly Region[] = [];
  let regionsOf: string | null = null;
  let failure: string | null = null;
  let saving = false;
  let pressed: Point | null = null;
  let lastClick: { readonly at: Point; readonly time: number } | null = null;

  const canvas = document.createElement("canvas");
  const erase = button({ label: "Erase", variant: "quiet", onPress: () => choose("erase") });
  const repaint = button({ label: "Repaint", variant: "quiet", onPress: () => choose("repaint") });
  const choices = el("datalist", { id: "label-editor-regions" });
  const regionInput = el("input", {
    type: "search",
    class: "edit-region",
    list: "label-editor-regions",
    "aria-label": "Region",
    placeholder: "Region",
    hidden: "",
  });
  const pick = button({
    label: "Pick",
    variant: "quiet",
    onPress: () => {
      picking = !picking;
      render();
    },
  });
  const list = el("ol", { class: "edit-list", "aria-label": "Edits" });
  const undo = button({
    label: "Undo",
    variant: "quiet",
    onPress: () => {
      change(now.slice(0, -1));
    },
  });
  const revert = button({
    label: "Revert",
    variant: "quiet",
    onPress: () => {
      change(kept?.edits ?? []);
    },
  });
  const save = button({ label: "Save", variant: "primary", onPress: () => void saveNow() });
  const bar = el("div", { class: "stage__bar edit-bar", role: "group", "aria-label": "Edit regions" }, erase, repaint, regionInput, choices, pick, list, undo, revert);

  function dirty(): boolean {
    return kept !== null && isDirty(kept.edits, now);
  }

  function draw(): void {
    if (target === null || kept === null) {
      viewer.setOverlay(OVERLAY, null);
      return;
    }
    const { size } = kept;
    const scale = DRAWN_SIDE / Math.max(size.width, size.height);
    canvas.width = Math.max(1, Math.round(size.width * scale));
    canvas.height = Math.max(1, Math.round(size.height * scale));
    const context = canvas.getContext("2d");
    if (context === null) {
      return;
    }
    const trace = (points: readonly Point[], close: boolean): void => {
      context.beginPath();
      for (const [index, point] of points.entries()) {
        if (index === 0) {
          context.moveTo(point.x * scale, point.y * scale);
        } else {
          context.lineTo(point.x * scale, point.y * scale);
        }
      }
      if (close) {
        context.closePath();
      }
    };
    context.lineWidth = 3;
    for (const edit of now) {
      // An erased area is dashed as well as coloured, so that the two kinds are told apart without the colour.
      context.setLineDash(edit.kind === "erase" ? [12, 8] : []);
      context.strokeStyle = edit.kind === "erase" ? ERASED : REPAINTED;
      context.fillStyle = edit.kind === "erase" ? "rgba(240, 122, 98, 0.3)" : "rgba(240, 168, 58, 0.3)";
      trace(edit.polygon, true);
      context.fill();
      context.stroke();
    }
    if (corners.length > 0) {
      context.setLineDash([]);
      context.strokeStyle = DRAWING;
      context.fillStyle = DRAWING;
      trace(corners, false);
      context.stroke();
      for (const corner of corners) {
        context.fillRect(corner.x * scale - 5, corner.y * scale - 5, 10, 10);
      }
    }
    viewer.setOverlay(OVERLAY, {
      image: canvas,
      transform: affineOnto({ width: canvas.width, height: canvas.height }, { x: 0, y: 0, ...target.section }),
    });
  }

  function render(): void {
    paint();
    options.changed();
  }

  function paint(): void {
    const editable = kept !== null && !saving;
    erase.disabled = !editable;
    repaint.disabled = !editable;
    erase.setAttribute("aria-pressed", tool === "erase" ? "true" : "false");
    repaint.setAttribute("aria-pressed", tool === "repaint" ? "true" : "false");
    regionInput.hidden = tool !== "repaint";
    pick.hidden = tool !== "repaint";
    pick.setAttribute("aria-pressed", picking ? "true" : "false");
    list.replaceChildren(
      ...now.map((edit, index) => {
        const text = editText(edit, regions);
        const remove = el("button", { type: "button", class: "edit-list__remove", "aria-label": `Remove ${text}, edit ${String(index + 1)}` }, icon("cross", 12));
        remove.disabled = saving;
        remove.addEventListener("click", () => {
          change(now.filter((_edit, at) => at !== index));
        });
        return el("li", { class: "edit-list__edit", "data-kind": edit.kind }, el("span", {}, text), remove);
      }),
    );
    undo.disabled = !editable || now.length === 0;
    revert.hidden = !dirty();
    save.hidden = kept === null;
    save.disabled = saving || !dirty();
    draw();
  }

  function change(edits: readonly LabelEdit[]): void {
    now = edits;
    failure = null;
    render();
  }

  async function loadRegions(folder: string): Promise<void> {
    if (regionsOf === folder) {
      return;
    }
    regionsOf = folder;
    regions = [];
    const outcome = await shell.invoke("view.regions", { project: folder });
    const read = outcome.ok ? parseRegions(outcome.result) : null;
    if (regionsOf !== folder) {
      return;
    }
    if (read === null) {
      regionsOf = null;
      return;
    }
    regions = read;
    choices.replaceChildren(...regions.map((entry) => el("option", { value: regionLabel(entry) })));
    setRegion(hovered);
    render();
  }

  function setRegion(id: number | null): void {
    const found = id === null ? null : (regions.find((entry) => entry.id === id) ?? null);
    if (found !== null) {
      region = found;
      regionInput.value = regionLabel(found);
    }
  }

  function choose(chosen: Tool): void {
    tool = tool === chosen ? null : chosen;
    corners = [];
    picking = false;
    if (tool === "repaint" && target !== null) {
      // The region the pointer was on is where a repainting most often starts from.
      if (region === null) {
        setRegion(hovered);
      }
      void loadRegions(target.folder);
    }
    render();
  }

  function close(): void {
    if (tool === null || kept === null) {
      return;
    }
    if (tool === "repaint" && region === null && corners.length >= 3) {
      regionInput.focus();
      return;
    }
    const edit = now.length < kept.editsLimit ? closed(tool, corners, region, kept.verticesLimit) : null;
    if (edit !== null) {
      corners = [];
      change([...now, edit]);
    }
  }

  async function pickAt(at: Point): Promise<void> {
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
      picking = false;
      render();
    }
  }

  function click(at: Point, scale: number): void {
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
      corners = [...corners, toLabels(at, target.section, kept.size)];
      draw();
    }
  }

  viewer.onPointer((report) => {
    if (report.type === "down") {
      pressed = { x: report.x, y: report.y };
    } else if (report.type === "up" && pressed !== null) {
      const scale = viewer.view()?.scale ?? 1;
      const moved = Math.hypot(report.x - pressed.x, report.y - pressed.y) * scale;
      pressed = null;
      if (moved <= CLICK_SLACK && report.pixel !== null) {
        click({ x: report.x, y: report.y }, scale);
      }
    } else if (report.type === "leave") {
      pressed = null;
    }
  });

  window.addEventListener("keydown", (event) => {
    if (target === null || tool === null || !bar.isConnected || event.target instanceof HTMLInputElement) {
      return;
    }
    if (event.key === "Enter" && corners.length > 0) {
      event.preventDefault();
      close();
    } else if (event.key === "Escape") {
      if (corners.length > 0) {
        corners = [];
      } else {
        tool = null;
        picking = false;
      }
      render();
    }
  });

  regionInput.addEventListener("input", () => {
    region = regionNamed(regions, regionInput.value);
  });

  async function saveNow(): Promise<void> {
    if (target === null || kept === null || saving || !dirty()) {
      return;
    }
    const mine = asked;
    saving = true;
    render();
    const outcome = await shell.invoke("review.labels.set", saveParams(target.folder, target.stem, now));
    if (mine !== asked) {
      return;
    }
    saving = false;
    const read = outcome.ok ? parseLabelEdits(outcome.result) : null;
    if (read === null) {
      failure = outcome.ok ? NOT_SAVED : failureSentence(outcome.error, NOT_SAVED);
      render();
      return;
    }
    kept = read;
    now = read.edits;
    failure = null;
    render();
    options.saved();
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
    kept = outcome.ok ? parseLabelEdits(outcome.result) : null;
    now = kept?.edits ?? [];
    if (now.some((edit) => edit.kind === "repaint")) {
      void loadRegions(wanted.folder);
    }
    render();
  }

  paint();
  return {
    bar,
    save,
    show(wanted) {
      asked += 1;
      target = wanted;
      kept = null;
      now = [];
      tool = null;
      corners = [];
      picking = false;
      failure = null;
      saving = false;
      render();
      if (wanted !== null) {
        void load(wanted);
      }
    },
    isDirty: dirty,
    notice: () => (failure !== null ? { tone: "fail", text: failure } : dirty() ? { tone: "warn", text: "Unsaved changes" } : null),
    pointedAt(id) {
      hovered = id;
    },
  };
}
