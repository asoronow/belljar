import type { InvokeOutcome } from "../api.mjs";
import { isRecord } from "./json.mjs";

/** One section of a project as the list of the project shows it. */
export interface SectionEntry {
  readonly stem: string;
  /** What was read of its image; empty where the project does not tell. */
  readonly meta: string;
}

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

/** The sections of a project from the answer to opening it, in its order; empty when it lists none. */
export function parseSections(opened: unknown): SectionEntry[] {
  const sections = isRecord(opened) ? opened["sections"] : null;
  if (!Array.isArray(sections)) {
    return [];
  }
  return sections.flatMap((section) =>
    isRecord(section) && typeof section["stem"] === "string" && section["stem"] !== ""
      ? [{ stem: section["stem"], meta: sectionMeta(section) }]
      : [],
  );
}

/**
 * What building the tiles of one section came to: null when they are built,
 * or the reason they are not. An answer that names the section nowhere is a
 * failure too, since nothing says its tiles are there.
 */
export function buildFailure(result: unknown, stem: string): string | null {
  if (!isRecord(result)) {
    return "The tiles could not be built";
  }
  const failed = Array.isArray(result["failed"]) ? result["failed"] : [];
  for (const entry of failed) {
    if (isRecord(entry) && entry["section"] === stem) {
      return typeof entry["error"] === "string" && entry["error"] !== "" ? entry["error"] : "The tiles could not be built";
    }
  }
  const done = [result["built"], result["current"]].some((list) => Array.isArray(list) && list.includes(stem));
  return done ? null : "The tiles could not be built";
}

/** The share of a build that is done, or null when the progress does not tell. */
export function buildFraction(current: number, total: number): number | null {
  return total > 0 && current >= 0 ? Math.min(1, current / total) : null;
}

export function positionText(pixel: { readonly x: number; readonly y: number } | null): string {
  return pixel === null ? "X —  Y —" : `X ${String(pixel.x)}  Y ${String(pixel.y)}`;
}
