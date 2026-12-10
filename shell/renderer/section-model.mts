import type { InvokeOutcome } from "../api.mjs";
import { isRecord } from "./json.mjs";
import { parsePyramid, type Pyramid } from "./pyramid.mjs";

export type SectionState = "done" | "failed" | "partial" | "empty";

/** One section of a project as the map of the project shows it. */
export interface SectionEntry {
  readonly stem: string;
  /** What was read of its image; empty where the project does not tell. */
  readonly meta: string;
  /** How far the steps are for it: all done, one failed, some done, or none run. */
  readonly state: SectionState;
}

export const SECTION_STATE_WORDS: Readonly<Record<SectionState, string>> = {
  done: "Done",
  failed: "Failed",
  partial: "In progress",
  empty: "Pending",
};

export interface SectionRoute {
  readonly folder: string;
  readonly stem: string;
}

const SECTION_HASH = "#section/";

/** The code a request is answered with when it was cancelled or a newer one took its place. */
export const CANCELLED_CODE = -32800;

/**
 * Whether a request was set aside, by a cancel or by a newer request of the
 * same query, which is no failure to tell the user of.
 */
export function isSuperseded(outcome: InvokeOutcome): boolean {
  return !outcome.ok && outcome.error.code === CANCELLED_CODE;
}

export type TilesAnswer =
  | { readonly tiles: "none" }
  | { readonly tiles: "unreadable" }
  | { readonly tiles: "ready"; readonly pyramid: Pyramid };

/**
 * What the main process answered of the tiles of a section. An answer that
 * is not one of its three, or whose meta is no pyramid, is unreadable.
 */
export function tilesAnswer(result: unknown): TilesAnswer {
  if (!isRecord(result)) {
    return { tiles: "unreadable" };
  }
  const { tiles } = result;
  if (tiles === "none") {
    return { tiles };
  }
  const pyramid = tiles === "ready" ? parsePyramid(result["meta"]) : null;
  return pyramid === null ? { tiles: "unreadable" } : { tiles: "ready", pyramid };
}

export function sectionHash(folder: string, stem: string): string {
  return `${SECTION_HASH}${encodeURIComponent(folder)}/${encodeURIComponent(stem)}`;
}

/** The section a hash names, or null when it names none. */
export function sectionOfHash(hash: string): SectionRoute | null {
  if (!hash.startsWith(SECTION_HASH)) {
    return null;
  }
  const parts = hash.slice(SECTION_HASH.length).split("/");
  const [folder, stem] = parts;
  if (parts.length !== 2 || folder === undefined || stem === undefined || folder === "" || stem === "") {
    return null;
  }
  try {
    return { folder: decodeURIComponent(folder), stem: decodeURIComponent(stem) };
  } catch {
    return null;
  }
}

function whole(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : null;
}

/** What is told of a section beside its name: the size of its image and its channels. */
export function sectionMeta(section: Record<string, unknown>): string {
  const width = whole(section["width"]);
  const height = whole(section["height"]);
  const channels = whole(section["channels"]);
  const parts = [
    width === null || height === null ? null : `${String(width)} × ${String(height)}`,
    channels === null ? null : `${String(channels)} ${channels === 1 ? "channel" : "channels"}`,
  ];
  return parts.filter((part) => part !== null).join(" · ");
}

/** How a section stands, from the steps run for it and the count of steps a project has. */
export function sectionState(steps: unknown, stepCount: number): SectionState {
  let done = 0;
  for (const step of isRecord(steps) ? Object.values(steps) : []) {
    const status = isRecord(step) ? step["status"] : null;
    if (status === "failed") {
      return "failed";
    }
    if (status === "done") {
      done += 1;
    }
  }
  if (done === 0) {
    return "empty";
  }
  return done >= stepCount ? "done" : "partial";
}

/**
 * What a project tells of the image of a section: its size. The channels a
 * project counts are the samples of a pixel, which is one for an image that
 * keeps each of its channels as a plane, so they are not told from it.
 */
export function sectionSize(section: Record<string, unknown>): string {
  return sectionMeta({ width: section["width"], height: section["height"] });
}

/** The sections of a project from the answer to opening it, in its order; empty when it lists none. */
export function parseSections(opened: unknown, stepCount: number): SectionEntry[] {
  const sections = isRecord(opened) ? opened["sections"] : null;
  if (!Array.isArray(sections)) {
    return [];
  }
  const read: SectionEntry[] = [];
  for (const section of sections) {
    if (isRecord(section) && typeof section["stem"] === "string" && section["stem"] !== "") {
      read.push({ stem: section["stem"], meta: sectionSize(section), state: sectionState(section["steps"], stepCount) });
    }
  }
  return read;
}

export type MapDensity = "roomy" | "close" | "dense";

/** How small the cells of a map are drawn, by how many it has. */
export function mapDensity(count: number): MapDensity {
  if (count <= 240) {
    return "roomy";
  }
  return count <= 2400 ? "close" : "dense";
}

/**
 * The cell a key moves to in a map of `count` cells laid out in rows of
 * `columns`, or null when the key moves nowhere. A move past an edge stays
 * where it is.
 */
export function movedCell(index: number, key: string, count: number, columns: number): number | null {
  if (count <= 0) {
    return null;
  }
  const perRow = Math.max(1, columns);
  const targets: Readonly<Record<string, number>> = {
    ArrowLeft: index - 1,
    ArrowRight: index + 1,
    ArrowUp: index - perRow,
    ArrowDown: index + perRow,
    Home: 0,
    End: count - 1,
  };
  if (!Object.hasOwn(targets, key)) {
    return null;
  }
  const target = targets[key];
  return target === undefined || target < 0 || target >= count ? index : target;
}

/** What is said of a section when its cell is pointed at or focused: its name, how it stands, and its image. */
export function cellText(section: SectionEntry): string {
  return [section.stem, SECTION_STATE_WORDS[section.state].toUpperCase(), section.meta].filter((part) => part !== "").join(" · ");
}

/** The count of the sections of each state that a map has any of, in a fixed order, as its name tells them. */
export function mapSummary(sections: readonly SectionEntry[]): string {
  const counts: Record<SectionState, number> = { done: 0, partial: 0, failed: 0, empty: 0 };
  for (const section of sections) {
    counts[section.state] += 1;
  }
  const order: readonly SectionState[] = ["done", "partial", "failed", "empty"];
  const parts = order.flatMap((state) => (counts[state] > 0 ? [`${String(counts[state])} ${SECTION_STATE_WORDS[state].toLowerCase()}`] : []));
  return `Sections: ${parts.length === 0 ? "none" : parts.join(", ")}`;
}

/** The two images a section can have: the one it is aligned by, and the one its cells are detected in. */
export type SectionImage = "alignment" | "detection";

export const IMAGE_CHOICES = [
  { value: "alignment", label: "Alignment" },
  { value: "detection", label: "Detection" },
] as const satisfies readonly { readonly value: SectionImage; readonly label: string }[];

/** Whether the server tells of tiles of a detection image for a section, which it does only where there is one. */
export function hasDetectionImage(status: unknown, stem: string): boolean {
  const told = isRecord(status) && Array.isArray(status["sections"]) ? status["sections"] : [];
  return told.some((entry: unknown) => isRecord(entry) && entry["section"] === stem && typeof entry["detection_tiles"] === "string");
}

export const NOT_BUILT = "The tiles could not be built";

/**
 * What building the tiles of one section came to: null when they are built,
 * or the reason they are not. An answer that names the section nowhere is a
 * failure too, since nothing says its tiles are there.
 */
export function buildFailure(result: unknown, stem: string): string | null {
  if (!isRecord(result)) {
    return NOT_BUILT;
  }
  const failed = Array.isArray(result["failed"]) ? result["failed"] : [];
  for (const entry of failed) {
    if (isRecord(entry) && entry["section"] === stem) {
      return typeof entry["error"] === "string" && entry["error"] !== "" ? entry["error"] : NOT_BUILT;
    }
  }
  const done = [result["built"], result["current"]].some((list) => Array.isArray(list) && list.includes(stem));
  return done ? null : NOT_BUILT;
}

/**
 * The share of a build that is done, or null when the progress does not
 * tell: the server counts the sections it has finished, so nothing is known
 * of a build until the first of them is.
 */
export function buildFraction(current: number, total: number): number | null {
  return total > 0 && current > 0 ? Math.min(1, current / total) : null;
}

export function positionText(pixel: { readonly x: number; readonly y: number } | null): string {
  return pixel === null ? "X —  Y —" : `X ${String(pixel.x)}  Y ${String(pixel.y)}`;
}
