import { isRecord, type Params } from "../api.mjs";
import type { Size } from "../shared/pyramid.mjs";
import { isRegion, type Region } from "./positions-model.mjs";
import type { Mark } from "./setup-model.mjs";
import type { Point } from "./viewer-model.mjs";

/** What the review says of the alignment of a section. */
export type Verdict = "accepted" | "flagged";

/** One section as the review of the alignment shows it. */
export interface ReviewSection {
  readonly stem: string;
  /** Whether the align step has run for it; a section that is not aligned has nothing to review. */
  readonly aligned: boolean;
  readonly review: Verdict | null;
  /** Whether the align step has to run for it again, as after a change of its position: the alignment shown is of before. */
  readonly stale?: boolean;
  /** What of its atlas slice the section shows. */
  readonly region: Region;
}

/** How a section stands in the review of the alignment. */
export type ReviewState = Verdict | "aligned" | "waiting" | "stale";

const MARKS: Readonly<Record<ReviewState, Mark>> = {
  accepted: { tone: "good", icon: "check", word: "ACCEPTED" },
  flagged: { tone: "warn", icon: "alert", word: "FLAGGED" },
  aligned: { tone: "plain", icon: "ring", word: "ALIGNED" },
  waiting: { tone: "plain", icon: "lock", word: "NOT ALIGNED" },
  stale: { tone: "warn", icon: "alert", word: "OUT OF DATE" },
};

/** How a section stands: not aligned, aligned before a change, or with what the review says of it. */
export function reviewState(section: ReviewSection): ReviewState {
  if (!section.aligned) {
    return "waiting";
  }
  if (section.stale === true) {
    return "stale";
  }
  return section.review ?? "aligned";
}

/** The sections with those marked whose alignment the status of the project tells is to be made again. */
export function withStale(sections: readonly ReviewSection[], status: unknown): readonly ReviewSection[] {
  const due = isRecord(status) && isRecord(status["due"]) ? status["due"]["align"] : null;
  const stems: readonly unknown[] = Array.isArray(due) ? due : [];
  return sections.map((section) => ({ ...section, stale: stems.includes(section.stem) }));
}

/**
 * What aligning one section again asks of the server.
 *
 * @returns `run`, the params of the step for that section alone, forced; and
 * `clear`, the change of the review that takes its verdict away, since the
 * alignment the verdict is of is gone.
 */
export function alignAgain(folder: string, stem: string): { readonly run: Params; readonly clear: Readonly<Record<string, null>> } {
  return {
    run: { project: folder, sections: [stem], force: true },
    clear: { [stem]: null },
  };
}

/** The status mark of a section in the row of the review. */
export function reviewMark(section: ReviewSection): Mark {
  return MARKS[reviewState(section)];
}

/** The sections of a review from the answer of the server, in its order; null when it is no such answer. */
export function parseReview(result: unknown): readonly ReviewSection[] | null {
  const sections = isRecord(result) ? result["sections"] : null;
  if (!Array.isArray(sections)) {
    return null;
  }
  const read: ReviewSection[] = [];
  for (const told of sections) {
    if (!isRecord(told) || typeof told["section"] !== "string" || typeof told["aligned"] !== "boolean") {
      return null;
    }
    const review = told["review"];
    read.push({
      stem: told["section"],
      aligned: told["aligned"],
      review: review === "accepted" || review === "flagged" ? review : null,
      region: isRegion(told["region"]) ? told["region"] : "A",
    });
  }
  return read;
}

const ALIGNMENT_HASH = "#alignment/";

/** The hash of the review of the alignment of a project. */
export function alignmentHash(folder: string): string {
  return `${ALIGNMENT_HASH}${encodeURIComponent(folder)}`;
}

/** The folder a hash of the review names, or null when it names none. */
export function folderOfAlignmentHash(hash: string): string | null {
  if (!hash.startsWith(ALIGNMENT_HASH) || hash.length === ALIGNMENT_HASH.length) {
    return null;
  }
  try {
    return decodeURIComponent(hash.slice(ALIGNMENT_HASH.length));
  } catch {
    return null;
  }
}

/** What "Accept all" sends: every aligned section without a verdict. A flagged one stays flagged. */
export function acceptAll(sections: readonly ReviewSection[]): Readonly<Record<string, Verdict>> {
  return Object.fromEntries(
    sections.filter((section) => section.aligned && section.review === null).map((section) => [section.stem, "accepted"]),
  );
}

/**
 * The section to show next: the first aligned one after `from` without a
 * verdict, going round; `from` itself when there is no other, and the first
 * aligned one when `from` names none.
 */
export function nextToReview(sections: readonly ReviewSection[], from: string | null): string | null {
  const at = sections.findIndex((section) => section.stem === from);
  for (let step = 1; step <= sections.length; step++) {
    const section = sections[(at + step) % sections.length];
    if (section?.aligned === true && section.review === null && section.stem !== from) {
      return section.stem;
    }
  }
  return at >= 0 ? from : (sections.find((section) => section.aligned)?.stem ?? null);
}

/** The aligned section a step before or after `from`, or `from` itself at either end. */
export function neighbour(sections: readonly ReviewSection[], from: string | null, by: -1 | 1): string | null {
  const aligned = sections.filter((section) => section.aligned);
  const at = aligned.findIndex((section) => section.stem === from);
  return aligned[at + by]?.stem ?? from;
}

/** Whether the review has said something of every aligned section, and there is one. */
export function reviewDone(sections: readonly ReviewSection[]): boolean {
  const aligned = sections.filter((section) => section.aligned);
  return aligned.length > 0 && aligned.every((section) => section.review !== null);
}

/** How many of the aligned sections are accepted, and how many flagged. */
export function reviewSummary(sections: readonly ReviewSection[]): string {
  const aligned = sections.filter((section) => section.aligned);
  const count = (verdict: Verdict): number => aligned.filter((section) => section.review === verdict).length;
  const parts = [`${String(count("accepted"))} / ${String(aligned.length)} accepted`];
  if (count("flagged") > 0) {
    parts.push(`${String(count("flagged"))} flagged`);
  }
  return parts.join(" · ");
}

/** The outlines of the labels of a section, and the size of the labels they are drawn from. */
export interface Outlines extends Size {
  readonly labels: Size;
  /** A PNG of the size of the outlines, in base64. */
  readonly png: string;
}

function side(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value > 0 ? value : null;
}

/** The outlines from the answer of the server; null when it is no such answer. */
export function parseOutlines(result: unknown): Outlines | null {
  if (!isRecord(result) || typeof result["outlines_png"] !== "string") {
    return null;
  }
  const [width, height, labelWidth, labelHeight] = ["width", "height", "label_width", "label_height"].map((name) => side(result[name]));
  if (width == null || height == null || labelWidth == null || labelHeight == null) {
    return null;
  }
  return { width, height, labels: { width: labelWidth, height: labelHeight }, png: result["outlines_png"] };
}

/** The pixel of the labels that lies under a pixel of the section, the labels being laid over the whole of it. */
export function labelPixel(pixel: Point, section: Size, labels: Size): Point {
  const along = (at: number, of: number, to: number): number => Math.min(to - 1, Math.max(0, Math.floor((at * to) / of)));
  return { x: along(pixel.x, section.width, labels.width), y: along(pixel.y, section.height, labels.height) };
}

/** The name of the region the server answered with; empty outside the brain. */
export function regionText(result: unknown): string {
  if (!isRecord(result) || typeof result["name"] !== "string") {
    return "";
  }
  return typeof result["acronym"] === "string" && result["acronym"] !== result["name"]
    ? `${result["acronym"]} · ${result["name"]}`
    : result["name"];
}

/** The tiles a thumbnail of a section is made of: the one tile of each channel at the smallest level. */
export function thumbnailTiles(pyramid: { readonly channels: number; readonly levels: readonly Size[] }): readonly string[] {
  const level = pyramid.levels.length - 1;
  return level < 0 ? [] : Array.from({ length: pyramid.channels }, (_channel, channel) => `${String(channel)}/${String(level)}/0_0`);
}

/** Where an image lies in a box it is fitted into whole, in the middle of it. */
export function fitWithin(image: Size, box: Size): Size & Point {
  const scale = Math.min(box.width / image.width, box.height / image.height);
  const width = Math.max(1, Math.round(image.width * scale));
  const height = Math.max(1, Math.round(image.height * scale));
  return { x: Math.round((box.width - width) / 2), y: Math.round((box.height - height) / 2), width, height };
}

/** The id of the region the server answered with; null outside the brain. */
export function regionId(result: unknown): number | null {
  const id = isRecord(result) ? result["id"] : null;
  return typeof id === "number" && id > 0 ? id : null;
}

/** The opacity a slider value of 0 to 100 stands for, from 0 to 1; opaque when the value is no number. */
export function opacityOf(percent: string): number {
  const value = Number(percent);
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value / 100)) : 1;
}
