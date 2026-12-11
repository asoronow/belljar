import { INVALID_PARAMS, type DeletedProject, type InvokeOutcome, isRecord } from "../api.mjs";
import { isAgeRange, type AgeRange } from "../shared/ages.mjs";
import { isRegion, type Region } from "./positions-model.mjs";
import type { Mark } from "./setup-model.mjs";

/** A project the list of projects remembers. */
export interface RecentProject {
  readonly folder: string;
  readonly name: string;
  /** True when the folder holds no project. */
  readonly missing: boolean;
}

/** How many sections of a project a step is done for. */
export interface StepCount {
  readonly step: string;
  readonly label: string;
  readonly done: number;
  readonly failed: number;
  /** The sections the step applies to, as the server counts them: none where the step is not for the project. */
  readonly total: number;
}

/** How far a review by the user is: the sections it accepted, of those it has to look at. */
export interface ReviewCount {
  readonly accepted: number;
  readonly flagged: number;
  readonly total: number;
}

/**
 * The marks of the two reviews on the sections: whose position is accepted,
 * which show only part of their atlas slice, and the verdict on each alignment.
 */
export interface ReviewMarks {
  readonly accepted: ReadonlySet<string>;
  readonly regions: ReadonlyMap<string, Region>;
  readonly verdicts: ReadonlyMap<string, "accepted" | "flagged">;
}

/** The marks of a project no review has looked at. */
export const NO_MARKS: ReviewMarks = { accepted: new Set(), regions: new Map(), verdicts: new Map() };

/** The sections each step is done for and has to do again, by step: what it read has changed since. */
export type Due = ReadonlyMap<string, ReadonlySet<string>>;

/** A project in which no step has a section to do again. */
export const NOTHING_DUE: Due = new Map();

/** What `project.status` tells of a project. */
export interface ProjectStatus {
  readonly name: string;
  readonly sectionCount: number;
  /** The steps the project tracks, in the order they are run. */
  readonly steps: readonly StepCount[];
  readonly reviews: { readonly positions: ReviewCount; readonly alignment: ReviewCount };
  readonly marks: ReviewMarks;
  readonly due: Due;
}

/** The steps a project is never held up by: they are run when the user asks, and nothing waits on them. */
export const OPTIONAL_STEPS: readonly string[] = ["sharpen"];

/** The steps the state of a project is told by: those that apply to a section of it and are not optional. */
export function countedSteps(status: ProjectStatus): readonly StepCount[] {
  return status.steps.filter((step) => step.total > 0 && !OPTIONAL_STEPS.includes(step.step));
}

/**
 * What is known of a listed project: its status, or why there is none. Null
 * while it is being asked, "unknown" when asking came to nothing.
 */
export type Standing = ProjectStatus | "missing" | "unreadable" | "unknown" | null;

/** How one step of a project stands, as a cell of its track shows it. */
export type CellState = "done" | "failed" | "partial" | "empty";

/** What a row of the list of projects offers. */
export type RowAction = "open" | "remove";

/** One project as the list of projects shows it. */
export interface ProjectRow {
  readonly folder: string;
  readonly name: string;
  readonly meta: string;
  readonly mark: Mark;
  readonly track: readonly CellState[];
  readonly trackLabel: string;
  readonly action: RowAction | null;
}

/** The settings of a project its screen tells of. */
export interface ProjectSettings {
  readonly pixelSizeUm: number | null;
  /** Whether the sections have a second image their cells are detected in. */
  readonly detection: boolean;
  /** The pixel size of the detection images: the one set, else the one the two sizes of a section give. */
  readonly detectionPixelSizeUm: number | null;
  readonly age: string;
  readonly imageType: string;
  readonly hemispheres: string;
}

const STEP_LABELS: Readonly<Record<string, string>> = {
  max_projection: "Max projection",
  sharpen: "Sharpen",
  estimate: "Estimate",
  align: "Align",
  detect: "Detect",
  count: "Count",
};

const AGE_LABELS: Readonly<Record<AgeRange, string>> = {
  adult: "Adult",
  p4_6: "P4-6",
  p7_10: "P7-10",
  p11_17: "P11-17",
  p18_27: "P18-27",
  p28_55: "P28-55",
};

const IMAGE_TYPE_LABELS: Readonly<Record<string, string>> = {
  auto: "Automatic image type",
  fluorescence: "Fluorescence",
  brightfield: "Brightfield",
};

const HEMISPHERE_LABELS: Readonly<Record<string, string>> = {
  whole: "Whole sections",
  left: "Left halves of the image",
  right: "Right halves of the image",
};

const MARKS = {
  done: { tone: "good", icon: "check", word: "DONE" },
  failed: { tone: "fail", icon: "cross", word: "FAILED" },
  ready: { tone: "plain", icon: "ring", word: "READY" },
  inProgress: { tone: "plain", icon: "half", word: "IN PROGRESS" },
  missing: { tone: "fail", icon: "cross", word: "MISSING" },
  unreadable: { tone: "fail", icon: "cross", word: "UNREADABLE" },
  checking: { tone: "plain", icon: "busy", word: "CHECKING" },
  unknown: { tone: "plain", icon: "ring", word: "UNKNOWN" },
} as const satisfies Record<string, Mark>;

function count(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : null;
}

/** The name of a step as the screens read it. */
export function stepLabelOf(step: string): string {
  return STEP_LABELS[step] ?? step.replaceAll("_", " ");
}

/** The projects `projects.recent` answered with; null when it is no such answer. */
export function parseRecent(result: unknown): readonly RecentProject[] | null {
  if (!isRecord(result) || !Array.isArray(result["projects"])) {
    return null;
  }
  const projects: RecentProject[] = [];
  for (const entry of result["projects"]) {
    if (isRecord(entry) && typeof entry["folder"] === "string" && typeof entry["name"] === "string") {
      projects.push({ folder: entry["folder"], name: entry["name"], missing: entry["missing"] === true });
    }
  }
  return projects;
}

/** What `project.status` answered; null when it is no such answer. */
export function parseStatus(result: unknown): ProjectStatus | null {
  if (!isRecord(result) || typeof result["name"] !== "string" || !isRecord(result["steps"])) {
    return null;
  }
  const sectionCount = count(result["section_count"]);
  if (sectionCount === null) {
    return null;
  }
  const due = new Map<string, ReadonlySet<string>>();
  for (const [step, stems] of Object.entries(isRecord(result["due"]) ? result["due"] : {})) {
    if (Array.isArray(stems)) {
      due.set(step, new Set(stems.filter((stem) => typeof stem === "string")));
    }
  }
  const steps: StepCount[] = [];
  for (const [step, counts] of Object.entries(result["steps"])) {
    const done = isRecord(counts) ? count(counts["done"]) : null;
    const failed = isRecord(counts) ? count(counts["failed"]) : null;
    const pending = isRecord(counts) ? count(counts["pending"]) : null;
    if (done === null || failed === null || pending === null) {
      return null;
    }
    // A section the step has to do again is not one it is done for.
    const standing = Math.max(0, done - (due.get(step)?.size ?? 0));
    steps.push({ step, label: stepLabelOf(step), done: standing, failed, total: pending + done + failed });
  }
  const reviews = isRecord(result["reviews"]) ? result["reviews"] : {};
  const positions = isRecord(reviews["positions"]) ? reviews["positions"] : {};
  const alignment = isRecord(reviews["alignment"]) ? reviews["alignment"] : {};
  const accepted = new Set((Array.isArray(positions["accepted"]) ? positions["accepted"] : []).filter((stem) => typeof stem === "string"));
  const regions = new Map<string, Region>();
  for (const [stem, region] of Object.entries(isRecord(positions["regions"]) ? positions["regions"] : {})) {
    if (isRegion(region)) {
      regions.set(stem, region);
    }
  }
  const verdicts = new Map<string, "accepted" | "flagged">();
  for (const [stem, verdict] of Object.entries(isRecord(alignment["sections"]) ? alignment["sections"] : {})) {
    if (verdict === "accepted" || verdict === "flagged") {
      verdicts.set(stem, verdict);
    }
  }
  const said = (verdict: string): number => [...verdicts.values()].filter((held) => held === verdict).length;
  return {
    name: result["name"],
    sectionCount,
    steps,
    reviews: {
      positions: { accepted: accepted.size, flagged: 0, total: count(positions["total"]) ?? 0 },
      alignment: { accepted: said("accepted"), flagged: said("flagged"), total: count(alignment["total"]) ?? 0 },
    },
    marks: { accepted, regions, verdicts },
    due,
  };
}

/** The settings of a project from the answer to opening it; null when it tells none. */
export function parseSettings(result: unknown): ProjectSettings | null {
  const settings = isRecord(result) ? result["settings"] : null;
  if (!isRecord(settings)) {
    return null;
  }
  const { pixel_size_um: pixel, detection_pixel_size_um: stated, age, image_type: imageType, hemispheres } = settings;
  if (typeof age !== "string" || typeof imageType !== "string" || typeof hemispheres !== "string") {
    return null;
  }
  const pixelSizeUm = typeof pixel === "number" ? pixel : null;
  const sections: unknown[] = isRecord(result) && Array.isArray(result["sections"]) ? result["sections"] : [];
  const paired = sections.find((section) => isRecord(section) && isRecord(section["detection"]));
  const widths = isRecord(paired) && isRecord(paired["detection"]) ? [paired["width"], paired["detection"]["width"]] : [];
  const [width, detectionWidth] = widths;
  const derived =
    pixelSizeUm !== null && typeof width === "number" && typeof detectionWidth === "number" && detectionWidth > 0
      ? Number(((pixelSizeUm * width) / detectionWidth).toPrecision(4))
      : null;
  return {
    pixelSizeUm,
    detection: paired !== undefined,
    detectionPixelSizeUm: typeof stated === "number" ? stated : derived,
    age,
    imageType,
    hemispheres,
  };
}

function cellOf(step: StepCount): CellState {
  if (step.failed > 0) {
    return "failed";
  }
  if (step.total > 0 && step.done >= step.total) {
    return "done";
  }
  return step.done > 0 ? "partial" : "empty";
}

function firstUnfinished(status: ProjectStatus): StepCount | null {
  return countedSteps(status).find((step) => cellOf(step) !== "done") ?? null;
}

/**
 * The one word of a project: FAILED before all else, DONE when nothing is left, READY while nothing is done.
 * A project without detection images ends with the review of its alignment, so it is done once that is.
 */
export function markOf(status: ProjectStatus): Mark {
  const counted = countedSteps(status);
  const cells = counted.map(cellOf);
  if (cells.includes("failed")) {
    return MARKS.failed;
  }
  const review = status.reviews.alignment;
  const reviewed = review.total > 0 && review.accepted + review.flagged >= review.total;
  const ends = counted.some((step) => step.step === "count") || reviewed;
  if (cells.length > 0 && cells.every((cell) => cell === "done")) {
    return ends ? MARKS.done : MARKS.inProgress;
  }
  return cells.every((cell) => cell === "empty") ? MARKS.ready : MARKS.inProgress;
}

/** How many sections there are, in words. */
export function sectionsText(sectionCount: number): string {
  return `${String(sectionCount)} ${sectionCount === 1 ? "section" : "sections"}`;
}

function statusMeta(status: ProjectStatus): string {
  const sections = sectionsText(status.sectionCount);
  const next = firstUnfinished(status);
  return markOf(status) === MARKS.inProgress && next !== null ? `${sections} · ${next.label} next` : sections;
}

/** The row of a remembered project, by what is known of it. */
export function rowOf(recent: RecentProject, standing: Standing): ProjectRow {
  const row = { folder: recent.folder, name: recent.name, track: [], trackLabel: "" };
  if (recent.missing || standing === "missing") {
    return { ...row, meta: "", mark: MARKS.missing, action: "remove" };
  }
  if (standing === "unreadable") {
    return { ...row, meta: "", mark: MARKS.unreadable, action: "remove" };
  }
  if (standing === null) {
    return { ...row, meta: "", mark: MARKS.checking, action: null };
  }
  if (standing === "unknown") {
    return { ...row, meta: "", mark: MARKS.unknown, action: "open" };
  }
  const track = countedSteps(standing).map(cellOf);
  const done = track.filter((cell) => cell === "done").length;
  return {
    ...row,
    name: standing.name,
    meta: statusMeta(standing),
    mark: markOf(standing),
    track,
    trackLabel: `${String(done)} of ${String(track.length)} steps done`,
    action: "open",
  };
}


/**
 * What an answer to `project.status` says of a project. The server refuses a
 * folder whose project it cannot read; any other failure, a time limit among
 * them, says nothing of the project.
 */
export function standingAfter(outcome: InvokeOutcome): Exclude<Standing, null> {
  if (!outcome.ok) {
    return outcome.error.kind === "failed" && outcome.error.code === INVALID_PARAMS ? "unreadable" : "unknown";
  }
  return parseStatus(outcome.result) ?? "unknown";
}

/** What the question before a deletion says goes to the trash. */
export const DELETE_REMOVES = "Moved to the trash: the project and its results (positions, alignments, counts, pictures)";

/** What the question before a deletion says stays. */
export const DELETE_KEEPS = "Kept: the original images";

/** Why a project cannot be deleted while one of its runs is under way. */
export const PROJECT_RUNNING = "A run of this project is in progress";

const NOT_DELETED = "The project could not be deleted";

/** What `shell.deleteProject` answered; null when it is no such answer. */
export function parseDeleted(result: unknown): DeletedProject | null {
  if (!isRecord(result) || typeof result["deleted"] !== "boolean" || !Array.isArray(result["failed"])) {
    return null;
  }
  return { deleted: result["deleted"], failed: result["failed"].filter((name) => typeof name === "string") };
}

/**
 * Why a deletion did not go through, in a sentence; null when the project is gone.
 *
 * @remarks What the main process refuses a deletion with is written for the user.
 */
export function notDeletedText(outcome: InvokeOutcome): string | null {
  if (!outcome.ok) {
    return outcome.error.kind === "refused" && outcome.error.message !== "" ? outcome.error.message : NOT_DELETED;
  }
  const told = parseDeleted(outcome.result);
  if (told?.deleted === true) {
    return null;
  }
  return told === null || told.failed.length === 0 ? NOT_DELETED : `Not moved to the trash: ${told.failed.join(", ")}`;
}

/** How many projects are asked about at once. */
export const STATUS_CALLS_AT_ONCE = 4;

/** How long an answer about a project is shown again without asking anew. */
export const STATUS_FRESH_MS = 5_000;

/** An answer about a project, with the time it came at. */
export interface Remembered {
  readonly standing: Exclude<Standing, null>;
  readonly at: number;
}

/** The answer remembered for a project, while it is fresh and says something of it. */
export function freshStanding(remembered: Remembered | undefined, now: number): Exclude<Standing, null> | null {
  if (remembered === undefined || remembered.standing === "unknown") {
    return null;
  }
  return now - remembered.at < STATUS_FRESH_MS ? remembered.standing : null;
}

/**
 * Run a task for each item, `limit` at most at a time, in the order of the
 * items. A task is expected not to reject.
 */
export async function eachLimited<Item>(
  items: readonly Item[],
  limit: number,
  task: (item: Item) => Promise<void>,
): Promise<void> {
  let next = 0;
  async function work(): Promise<void> {
    while (next < items.length) {
      const item = items[next++];
      if (item !== undefined) {
        await task(item);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, items.length)) }, work));
}

/** The line under the name of a project: its sections and, when they are known, its settings. */
export function projectMeta(status: ProjectStatus, settings: ProjectSettings | null): string {
  const parts = [sectionsText(status.sectionCount)];
  if (settings !== null) {
    parts.push(
      isAgeRange(settings.age) ? AGE_LABELS[settings.age] : settings.age,
      settings.pixelSizeUm === null ? "Pixel size not set" : `${String(settings.pixelSizeUm)} µm / px`,
      ...(settings.detection && settings.detectionPixelSizeUm !== null ? [`Detection ${String(settings.detectionPixelSizeUm)} µm / px`] : []),
      HEMISPHERE_LABELS[settings.hemispheres] ?? settings.hemispheres,
      IMAGE_TYPE_LABELS[settings.imageType] ?? settings.imageType,
    );
  }
  return parts.join(" · ");
}

const PROJECT_HASH = "#project/";

/** The hash of the screen of a project. */
export function projectHash(folder: string): string {
  return `${PROJECT_HASH}${encodeURIComponent(folder)}`;
}

/** The folder a hash names, or null when it names no project. */
export function folderOfHash(hash: string): string | null {
  if (!hash.startsWith(PROJECT_HASH) || hash.length === PROJECT_HASH.length) {
    return null;
  }
  try {
    return decodeURIComponent(hash.slice(PROJECT_HASH.length));
  } catch {
    return null;
  }
}
