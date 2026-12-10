import type { Params } from "../api.mjs";
import { isRecord } from "./json.mjs";
import type { Point, Size } from "./viewer-model.mjs";

/** A change to the labels of a section: an area put outside the brain, or given to a region. */
export type LabelEdit =
  | { readonly kind: "erase"; readonly polygon: readonly Point[] }
  | { readonly kind: "repaint"; readonly polygon: readonly Point[]; readonly region: number };

export interface LabelEdits {
  /** The size of the label map the polygons are given in. */
  readonly size: Size;
  readonly edits: readonly LabelEdit[];
  readonly editsLimit: number;
  readonly verticesLimit: number;
}

export interface Region {
  readonly id: number;
  readonly acronym: string;
  readonly name: string;
}

function whole(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : null;
}

function parseEdit(edit: unknown): LabelEdit | null {
  if (!isRecord(edit) || !Array.isArray(edit["polygon"]) || edit["polygon"].length < 3) {
    return null;
  }
  const polygon: Point[] = [];
  for (const corner of edit["polygon"]) {
    const [x, y]: unknown[] = Array.isArray(corner) ? corner : [];
    if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y)) {
      return null;
    }
    polygon.push({ x, y });
  }
  if (edit["kind"] === "erase") {
    return { kind: "erase", polygon };
  }
  const region = whole(edit["region"]);
  return edit["kind"] === "repaint" && region !== null ? { kind: "repaint", polygon, region } : null;
}

/** What the server answered of the edits of a section, or null when it is not written as that. */
export function parseLabelEdits(result: unknown): LabelEdits | null {
  if (!isRecord(result) || !Array.isArray(result["edits"])) {
    return null;
  }
  const [width, height, editsLimit, verticesLimit] = ["width", "height", "edits_limit", "vertices_limit"].map((name) => whole(result[name]));
  const edits = result["edits"].map(parseEdit);
  if (width == null || height == null || editsLimit == null || verticesLimit == null) {
    return null;
  }
  return edits.every((edit) => edit !== null) ? { size: { width, height }, edits, editsLimit, verticesLimit } : null;
}

export function parseRegions(result: unknown): readonly Region[] | null {
  if (!isRecord(result) || !Array.isArray(result["regions"])) {
    return null;
  }
  const regions: Region[] = [];
  for (const entry of result["regions"]) {
    const id = isRecord(entry) ? whole(entry["id"]) : null;
    if (!isRecord(entry) || id === null || typeof entry["acronym"] !== "string" || typeof entry["name"] !== "string") {
      return null;
    }
    regions.push({ id, acronym: entry["acronym"], name: entry["name"] });
  }
  return regions;
}

/** A region as it is written where one is chosen and where an edit is listed. */
export function regionLabel(region: Region): string {
  return region.acronym === region.name ? region.name : `${region.acronym} · ${region.name}`;
}

/**
 * The region a text names: one written as `regionLabel` writes it, or by its
 * acronym or its name alone, whatever the case. Null when none or several
 * are named.
 */
export function regionNamed(regions: readonly Region[], text: string): Region | null {
  const wanted = text.trim().toLowerCase();
  if (wanted === "") {
    return null;
  }
  const exact = regions.filter((region) => regionLabel(region).toLowerCase() === wanted || region.acronym.toLowerCase() === wanted);
  const found = exact.length > 0 ? exact : regions.filter((region) => region.name.toLowerCase() === wanted);
  return found.length === 1 ? (found[0] ?? null) : null;
}

/** A place of the section in pixels of its label map, kept inside it. */
export function toLabels(at: Point, section: Size, labels: Size): Point {
  const along = (value: number, of: number, to: number): number => Math.min(to, Math.max(0, Number(((value * to) / of).toFixed(2))));
  return { x: along(at.x, section.width, labels.width), y: along(at.y, section.height, labels.height) };
}

export function editText(edit: LabelEdit, regions: readonly Region[]): string {
  if (edit.kind === "erase") {
    return "Erase";
  }
  const region = regions.find((candidate) => candidate.id === edit.region);
  return `Repaint · ${region?.acronym ?? String(edit.region)}`;
}

export function isDirty(saved: readonly LabelEdit[], now: readonly LabelEdit[]): boolean {
  return JSON.stringify(saved) !== JSON.stringify(now);
}

export function saveParams(project: string, section: string, edits: readonly LabelEdit[]): Params {
  return {
    project,
    section,
    edits: edits.map((edit) => ({
      kind: edit.kind,
      polygon: edit.polygon.map((corner) => [corner.x, corner.y]),
      ...(edit.kind === "repaint" ? { region: edit.region } : {}),
    })),
  };
}

/**
 * The edit a drawn outline makes, or null while it cannot be closed: an area
 * has three corners at least and no more than the server takes, and a
 * repainted one a region.
 */
export function closed(tool: "erase" | "repaint", corners: readonly Point[], region: Region | null, verticesLimit: number): LabelEdit | null {
  if (corners.length < 3 || corners.length > verticesLimit) {
    return null;
  }
  if (tool === "erase") {
    return { kind: "erase", polygon: corners };
  }
  return region === null ? null : { kind: "repaint", polygon: corners, region: region.id };
}
