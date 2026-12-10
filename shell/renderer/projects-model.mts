import type { InvokeOutcome } from "../api.mjs";
import { isAgeRange, type AgeRange } from "./ages.mjs";
import { REFUSED_BY_SERVER } from "./failure.mjs";
import { isRecord } from "./json.mjs";
import type { Mark } from "./setup-model.mjs";

export interface RecentProject {
  readonly folder: string;
  readonly name: string;
  /** True when the folder holds no project any more. */
  readonly missing: boolean;
}

export interface StepCount {
  readonly step: string;
  readonly label: string;
  readonly done: number;
  readonly failed: number;
}

export interface ProjectStatus {
  readonly name: string;
  readonly sectionCount: number;
  /** The steps the project tracks, in the order they are run. */
  readonly steps: readonly StepCount[];
}

/**
 * What is known of a listed project: its status, or why there is none. Null
 * while it is being asked, "unknown" when asking came to nothing.
 */
export type Standing = ProjectStatus | "missing" | "unreadable" | "unknown" | null;

export type CellState = "done" | "failed" | "partial" | "empty";

export type RowAction = "open" | "remove";

export interface ProjectRow {
  readonly folder: string;
  readonly name: string;
  readonly meta: string;
  readonly mark: Mark;
  readonly track: readonly CellState[];
  readonly trackLabel: string;
  readonly action: RowAction | null;
}

export interface StripStep {
  readonly label: string;
  readonly count: string;
  readonly state: CellState;
  readonly mark: Mark;
}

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
  pending: { tone: "plain", icon: "ring", word: "PENDING" },
} as const satisfies Record<string, Mark>;

function count(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 ? value : null;
}

function labelOf(step: string): string {
  return STEP_LABELS[step] ?? step.replaceAll("_", " ");
}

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

export function parseStatus(result: unknown): ProjectStatus | null {
  if (!isRecord(result) || typeof result["name"] !== "string" || !isRecord(result["steps"])) {
    return null;
  }
  const sectionCount = count(result["section_count"]);
  if (sectionCount === null) {
    return null;
  }
  const steps: StepCount[] = [];
  for (const [step, counts] of Object.entries(result["steps"])) {
    const done = isRecord(counts) ? count(counts["done"]) : null;
    const failed = isRecord(counts) ? count(counts["failed"]) : null;
    if (done === null || failed === null) {
      return null;
    }
    steps.push({ step, label: labelOf(step), done, failed });
  }
  return { name: result["name"], sectionCount, steps };
}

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

function cellOf(step: StepCount, sectionCount: number): CellState {
  if (step.failed > 0) {
    return "failed";
  }
  if (sectionCount > 0 && step.done >= sectionCount) {
    return "done";
  }
  return step.done > 0 ? "partial" : "empty";
}

function firstUnfinished(status: ProjectStatus): StepCount | null {
  return status.steps.find((step) => cellOf(step, status.sectionCount) !== "done") ?? null;
}

/** The one word of a project: FAILED before all else, DONE when nothing is left, READY while nothing is done. */
export function markOf(status: ProjectStatus): Mark {
  const cells = status.steps.map((step) => cellOf(step, status.sectionCount));
  if (cells.includes("failed")) {
    return MARKS.failed;
  }
  if (cells.length > 0 && cells.every((cell) => cell === "done")) {
    return MARKS.done;
  }
  return cells.every((cell) => cell === "empty") ? MARKS.ready : MARKS.inProgress;
}

export function sectionsText(sectionCount: number): string {
  return `${String(sectionCount)} ${sectionCount === 1 ? "section" : "sections"}`;
}

function statusMeta(status: ProjectStatus): string {
  const sections = sectionsText(status.sectionCount);
  const next = firstUnfinished(status);
  return markOf(status) === MARKS.inProgress && next !== null ? `${sections} · ${next.label} next` : sections;
}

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
  const track = standing.steps.map((step) => cellOf(step, standing.sectionCount));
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
    return outcome.error.kind === "failed" && outcome.error.code === REFUSED_BY_SERVER ? "unreadable" : "unknown";
  }
  return parseStatus(outcome.result) ?? "unknown";
}

/** How many projects are asked about at once. */
export const STATUS_CALLS_AT_ONCE = 4;

/** How long an answer about a project is shown again without asking anew. */
export const STATUS_FRESH_MS = 5_000;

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

const STRIP_MARKS: Readonly<Record<CellState, Mark>> = {
  done: MARKS.done,
  failed: MARKS.failed,
  partial: MARKS.inProgress,
  empty: MARKS.pending,
};

export function stripOf(status: ProjectStatus): readonly StripStep[] {
  return status.steps.map((step) => {
    const state = cellOf(step, status.sectionCount);
    return {
      label: step.label,
      count: `${String(step.done)} / ${String(status.sectionCount)}`,
      state,
      mark: STRIP_MARKS[state],
    };
  });
}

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
