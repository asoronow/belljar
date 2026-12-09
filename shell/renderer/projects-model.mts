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

/** What is known of a listed project: its status, or why there is none. */
export type Standing = ProjectStatus | "missing" | "unreadable" | null;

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

const AGE_LABELS: Readonly<Record<string, string>> = {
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
  both: "Both hemispheres",
  one: "One hemisphere",
};

const MARKS = {
  done: { tone: "good", icon: "check", word: "DONE" },
  failed: { tone: "fail", icon: "cross", word: "FAILED" },
  ready: { tone: "plain", icon: "ring", word: "READY" },
  inProgress: { tone: "plain", icon: "half", word: "IN PROGRESS" },
  missing: { tone: "fail", icon: "cross", word: "MISSING" },
  unreadable: { tone: "fail", icon: "cross", word: "UNREADABLE" },
  checking: { tone: "plain", icon: "busy", word: "CHECKING" },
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
  const { pixel_size_um: pixel, age, image_type: imageType, hemispheres } = settings;
  if (typeof age !== "string" || typeof imageType !== "string" || typeof hemispheres !== "string") {
    return null;
  }
  return { pixelSizeUm: typeof pixel === "number" ? pixel : null, age, imageType, hemispheres };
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
      AGE_LABELS[settings.age] ?? settings.age,
      settings.pixelSizeUm === null ? "Pixel size not set" : `${String(settings.pixelSizeUm)} µm / px`,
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
