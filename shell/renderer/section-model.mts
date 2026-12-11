import { type InvokeOutcome, isRecord } from "../api.mjs";
import type { Region } from "./positions-model.mjs";
import { NO_MARKS, NOTHING_DUE, stepLabelOf, type Due, type ReviewMarks } from "./projects-model.mjs";
import { parsePyramid, type Pyramid } from "../shared/pyramid.mjs";

/** How a section of a project stands, as `sectionStanding` tells it. */
export type SectionState = "running" | "failed" | "flagged" | "review" | "done" | "partial" | "empty";

/** An image of a section as the list of the sections shows it. */
export interface ImageTold {
  /** The name of its file. */
  readonly name: string;
  /** Its size in pixels; empty where the project does not tell. */
  readonly size: string;
  /** What else is worth telling of it before it is used: its channels and its planes, where it has several. */
  readonly notes: string;
  /** Why the server tells it is large for this computer, empty when it gives no reason; null when it does not say so. */
  readonly large: string | null;
  /** Why the server does not take an image of its format, empty when it gives no reason; null when it takes it. */
  readonly refused: string | null;
}

/** The line shown under the folders of images on what size of image is supported; null while there is none. */
export const IMAGE_SIZE_HINT: string | null = null;

/** What a list of images tells when the format of some is not taken; null when all are. */
export function refusedText(sections: readonly SectionEntry[]): string | null {
  const count = sections.flatMap((section) => [section.alignment, section.detection]).filter((image) => image != null && image.refused !== null).length;
  return count === 0 ? null : `${String(count)} ${count === 1 ? "image is" : "images are"} not in a format that is read`;
}

/** What a list of images tells when some are large: a warning, and never a reason not to go on. */
export function largeText(sections: readonly SectionEntry[]): string | null {
  const count = sections.flatMap((section) => [section.alignment, section.detection]).filter((image) => image != null && image.large !== null).length;
  return count === 0 ? null : `${String(count)} large ${count === 1 ? "image" : "images"} · this computer may not have the memory for ${count === 1 ? "it" : "them"}`;
}

/** One section of a project as the map and the list of the project show it. */
export interface SectionEntry {
  readonly stem: string;
  /** The image it is aligned by. */
  readonly alignment: ImageTold;
  /** The image its cells are detected in; null when it has none. */
  readonly detection: ImageTold | null;
  /** How it stands, as `sectionStanding` tells it. */
  readonly state: SectionState;
  /** The step that failed for it and why, in plain words; null when none did. */
  readonly failure: string | null;
  /** What of its atlas slice it shows. */
  readonly region: Region;
}

/** The fixed marks of the two images of a section. */
export const IMAGE_MARKS = { alignment: "ALIGN", detection: "DETECT", none: "NONE" } as const;

/** The words each state of a section is told in. */
export const SECTION_STATE_WORDS: Readonly<Record<SectionState, string>> = {
  running: "Running",
  failed: "Failed",
  flagged: "Flagged",
  review: "Needs review",
  done: "Done",
  partial: "Steps left",
  empty: "Pending",
};

/** The section a hash of the Section view names. */
export interface SectionRoute {
  readonly folder: string;
  readonly stem: string;
}

const SECTION_HASH = "#section/";

/** The code a request is answered with when it is cancelled or a newer one takes its place. */
export const CANCELLED_CODE = -32800;

/**
 * Whether the server set a request aside, for a cancel or for a newer request
 * of the same query, which is no failure to tell the user of.
 */
export function isSuperseded(outcome: InvokeOutcome): boolean {
  return !outcome.ok && outcome.error.code === CANCELLED_CODE;
}

/** How the tiles of a section stand, with their pyramid when they are ready. */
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

/** The hash of the view of one section of a project. */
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

/**
 * What a project tells of the image of a section: its size. The channels a
 * project counts are the samples of a pixel, which is one for an image that
 * keeps each of its channels as a plane, so they are not told from it.
 */
export function sectionSize(section: Record<string, unknown>): string {
  return sectionMeta({ width: section["width"], height: section["height"] });
}

/** The notes of an image: how many channels it has, and how many planes each, when more than one. */
export function imageNotes(image: Record<string, unknown>): string {
  const [channels, planes] = ["channels", "planes"].map((name) => whole(image[name]));
  const notes = [channels != null && channels > 1 ? `${String(channels)} channels` : null, planes != null && planes > 1 ? `${String(planes)} planes` : null];
  return notes.filter((note) => note !== null).join(" · ");
}

function imageTold(image: Record<string, unknown>): ImageTold {
  const source = typeof image["source"] === "string" ? image["source"] : "";
  const size = isRecord(image["size"]) ? image["size"] : {};
  const format = isRecord(image["format"]) ? image["format"] : {};
  const said = (reason: unknown): string => (typeof reason === "string" ? reason : "");
  return {
    name: source.split(/[\\/]/).pop() ?? "",
    size: sectionSize(image),
    notes: imageNotes(image),
    large: size["level"] === "large" ? said(size["reason"]) : null,
    refused: format["ok"] === false ? said(format["reason"]) : null,
  };
}

/** The steps the state of a section is told by, in their order. Sharpening is run when asked and tells nothing of it. */
const SECTION_STEPS = ["max_projection", "estimate", "align", "detect", "count"] as const;
const OF_DETECTION: readonly string[] = ["detect", "count"];

/** The images of the sections of a project that are stacks, from the answer to opening it. */
export function stackedImages(opened: unknown): readonly SectionImage[] {
  const sections: unknown[] = isRecord(opened) && Array.isArray(opened["sections"]) ? opened["sections"] : [];
  const stacked = (image: unknown): boolean => isRecord(image) && typeof image["planes"] === "number" && image["planes"] > 1;
  const found: SectionImage[] = [];
  if (sections.some(stacked)) {
    found.push("alignment");
  }
  if (sections.some((section) => isRecord(section) && stacked(section["detection"]))) {
    found.push("detection");
  }
  return found;
}

const NO_REASON = "The step failed for this section";

/**
 * Why a step failed, in plain words.
 *
 * @remarks A failure without a known cause is told as that and no more: a
 * project made by an earlier version can keep the words of an exception for it.
 */
export function failureReason(summary: unknown): string {
  const reason = isRecord(summary) ? summary["reason"] : null;
  const error = isRecord(summary) ? summary["error"] : null;
  return typeof reason === "string" && reason !== "failed" && typeof error === "string" && error !== "" ? error : NO_REASON;
}

/**
 * How a section stands, from the state of its steps, the marks of the
 * reviews and whether a step is running on it.
 *
 * @remarks The first of these that holds: a step is running on it; the last
 * step that failed for it has no step done after it; its alignment is
 * flagged; a review has yet to look at it, its alignment once made and its
 * position until then; every step is done; some are; none is. Of the steps,
 * a max projection applies only where an image of the section is a stack,
 * and detection and counting only where it has a detection image. A step
 * that has the section to do again is not done for it.
 *
 * @param again - The sections each step has to do again, as the status of the project tells them.
 */
export function sectionStanding(
  section: Record<string, unknown>,
  marks: ReviewMarks = NO_MARKS,
  running = false,
  again: Due = NOTHING_DUE,
): Pick<SectionEntry, "state" | "failure"> {
  const steps = isRecord(section["steps"]) ? section["steps"] : {};
  const paired = isRecord(section["detection"]);
  const detection = isRecord(section["detection"]) ? section["detection"] : {};
  const stem = typeof section["stem"] === "string" ? section["stem"] : "";
  const stacked = [section["planes"], detection["planes"]].some((planes) => typeof planes === "number" && planes > 1);
  const done = new Set<string>();
  let due = 0;
  let failure: string | null = null;
  for (const step of SECTION_STEPS) {
    if ((step === "max_projection" && !stacked) || (OF_DETECTION.includes(step) && !paired)) {
      continue;
    }
    const told = steps[step];
    const status = isRecord(told) ? told["status"] : null;
    due += 1;
    if (again.get(step)?.has(stem) === true) {
      continue;
    }
    if (status === "done") {
      done.add(step);
      failure = null;
    } else if (status === "failed") {
      failure = `${stepLabelOf(step)}: ${failureReason(isRecord(told) ? told["summary"] : null)}`;
    }
  }
  const state = (): SectionState => {
    if (running) {
      return "running";
    }
    if (failure !== null) {
      return "failed";
    }
    if (marks.verdicts.get(stem) === "flagged") {
      return "flagged";
    }
    const unseen = done.has("align") ? !marks.verdicts.has(stem) : done.has("estimate") && !marks.accepted.has(stem);
    if (unseen) {
      return "review";
    }
    if (done.size === 0) {
      return "empty";
    }
    return done.size >= due ? "done" : "partial";
  };
  return { state: state(), failure: running ? null : failure };
}

/**
 * The sections of a project from the answer to opening it, or of a project
 * that is yet to be made from the answer to previewing it, in its order;
 * empty when it lists none.
 *
 * @param running - The section a step is running on; null when none is.
 * @param again - The sections each step has to do again, as the status of the project tells them.
 */
export function parseSections(
  opened: unknown,
  marks: ReviewMarks = NO_MARKS,
  running: string | null = null,
  again: Due = NOTHING_DUE,
): SectionEntry[] {
  const sections = isRecord(opened) ? opened["sections"] : null;
  if (!Array.isArray(sections)) {
    return [];
  }
  const read: SectionEntry[] = [];
  for (const section of sections) {
    if (isRecord(section) && typeof section["stem"] === "string" && section["stem"] !== "") {
      read.push({
        stem: section["stem"],
        alignment: imageTold(section),
        detection: isRecord(section["detection"]) ? imageTold(section["detection"]) : null,
        ...sectionStanding(section, marks, section["stem"] === running, again),
        region: marks.regions.get(section["stem"]) ?? "A",
      });
    }
  }
  return read;
}

/** How closely the cells of a map of sections are set. */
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

/** What is said of a section when its cell is pointed at or focused: its name, how it stands, and why a step failed for it. */
export function cellText(section: SectionEntry): string {
  return [section.stem, SECTION_STATE_WORDS[section.state].toUpperCase(), section.failure ?? ""].filter((part) => part !== "").join(" · ");
}

/** The count of the sections of each state that a map has any of, in a fixed order, as its name tells them. */
export function mapSummary(sections: readonly SectionEntry[]): string {
  const counts: Record<SectionState, number> = { running: 0, failed: 0, flagged: 0, review: 0, done: 0, partial: 0, empty: 0 };
  for (const section of sections) {
    counts[section.state] += 1;
  }
  const order: readonly SectionState[] = ["done", "running", "review", "flagged", "failed", "partial", "empty"];
  const parts = order.flatMap((state) => (counts[state] > 0 ? [`${String(counts[state])} ${SECTION_STATE_WORDS[state].toLowerCase()}`] : []));
  return `Sections: ${parts.length === 0 ? "none" : parts.join(", ")}`;
}

/** The two images a section can have: the one it is aligned by, and the one its cells are detected in. */
export type SectionImage = "alignment" | "detection";

/** The images of a section the viewer is chosen among. */
export const IMAGE_CHOICES = [
  { value: "alignment", label: "Alignment" },
  { value: "detection", label: "Detection" },
] as const satisfies readonly { readonly value: SectionImage; readonly label: string }[];

/** Whether the server tells of tiles of a detection image for a section, which it does only where there is one. */
export function hasDetectionImage(status: unknown, stem: string): boolean {
  const told = isRecord(status) && Array.isArray(status["sections"]) ? status["sections"] : [];
  return told.some((entry: unknown) => isRecord(entry) && entry["section"] === stem && typeof entry["detection_tiles"] === "string");
}

/** Said of tiles that could not be built, when the server gives no reason. */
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
 * The share of a build that is done, or null when the progress does not tell.
 *
 * @remarks The server counts the sections it has finished, so nothing is
 * known of a build until the first of them is.
 */
export function buildFraction(current: number, total: number): number | null {
  return total > 0 && current > 0 ? Math.min(1, current / total) : null;
}

/** The pixel under the pointer as the viewer reads it; dashes when the pointer is off the section. */
export function positionText(pixel: { readonly x: number; readonly y: number } | null): string {
  return pixel === null ? "X —  Y —" : `X ${String(pixel.x)}  Y ${String(pixel.y)}`;
}
