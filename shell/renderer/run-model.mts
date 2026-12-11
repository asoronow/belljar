import { isRecord, type JobProgress, type StepMethod } from "../api.mjs";
import { alignmentHash } from "./alignment-model.mjs";
import { detectionsHash } from "./detections-model.mjs";
import { OPTIONAL_STEPS, type ProjectStatus, type ReviewCount } from "./projects-model.mjs";
import { formatElapsed, type Mark } from "./setup-model.mjs";
import { isSettingsStep, type SettingsStep } from "./step-settings-model.mjs";

/** The steps the window runs, in the order they are run. */
export const RUN_STEPS = ["max_projection", "sharpen", "estimate", "align", "detect", "count"] as const;
/** A step the window runs. */
export type RunStep = (typeof RUN_STEPS)[number];

/** The method of the server that runs a step. */
export function stepMethod(step: RunStep): StepMethod {
  return `pipeline.${step}`;
}

/** How a row of the steps stands. */
export type RowState = "done" | "ready" | "optional" | "needs" | "queued" | "running" | "failed" | "locked" | "absent";

/** The images of a section a step works on. */
export type StepImage = "alignment" | "detection";

const NO_DETECTION_IMAGES = "No detection images";

/** What a row of the steps offers: a step to run, or a screen to open. */
export type RowAction =
  | { readonly kind: "run"; readonly step: RunStep }
  | { readonly kind: "link"; readonly href: string };

/** One row of the steps of a project: a step to run, or a review to open. */
export interface StepRow {
  readonly key: string;
  readonly label: string;
  /** The images the step works on; none for a step that reads the outputs of others only. */
  readonly images: readonly StepImage[];
  readonly state: RowState;
  readonly mark: Mark;
  /** How far the step is, in a few characters; empty where nothing is counted. */
  readonly count: string;
  readonly action: RowAction | null;
  /** The step whose settings the row opens; null for a row that has none, or none to change at the moment. */
  readonly settings: SettingsStep | null;
  /** Where what the step made is looked at; null while there is nothing to see. */
  readonly review: string | null;
}

/** How far a run is, as its reports tell it. */
export interface Reported {
  /** False while the step waits behind another job of the server. */
  readonly started: boolean;
  readonly current: number;
  readonly total: number;
  readonly section: string | null;
  /** What the work of the section is at, as the server tells it; null where it tells none. */
  readonly stage: string | null;
  /** When the step began the section it is at, by the clock of the window. */
  readonly since: number;
}

/** A step the window has asked for and that is not answered yet. */
export interface Running extends Reported {
  readonly step: RunStep;
}

/** A step asked for and not yet taken up. */
export function queued(step: RunStep, now: number): Running {
  return { step, started: false, current: 0, total: 0, section: null, stage: null, since: now };
}

/** What the last run of a step did, for the row of the step to tell. */
export interface LastRun {
  readonly step: RunStep;
  readonly done: number;
  readonly skipped: number;
}

/** What a run that ended tells it did, from its result. */
export function lastRun(step: RunStep, result: unknown): LastRun {
  const metrics = isRecord(result) && isRecord(result["metrics"]) ? result["metrics"] : {};
  const of = (name: string): number => (typeof metrics[name] === "number" ? metrics[name] : 0);
  return { step, done: of("sections_done"), skipped: of("sections_skipped") };
}

/** A section a run failed for, with the reason. */
export interface FailedSection {
  readonly section: string;
  readonly error: string;
}

const MARKS: Readonly<Record<RowState, Mark>> = {
  done: { tone: "good", icon: "check", word: "DONE" },
  ready: { tone: "plain", icon: "ring", word: "READY" },
  optional: { tone: "plain", icon: "ring", word: "OPTIONAL" },
  needs: { tone: "warn", icon: "alert", word: "NEEDS YOU" },
  queued: { tone: "plain", icon: "busy", word: "QUEUED" },
  running: { tone: "run", icon: "busy", word: "RUNNING" },
  failed: { tone: "fail", icon: "cross", word: "FAILED" },
  locked: { tone: "plain", icon: "lock", word: "LOCKED" },
  absent: { tone: "plain", icon: "lock", word: "NOT USED" },
};

interface RowSpec {
  readonly key: string;
  readonly label: string;
  readonly kind: "step" | "positions" | "review";
  /** The images it works on; a max projection works on those that are stacks. */
  readonly images: readonly StepImage[] | "stacks";
  /** The steps of which one section at least must be done before this row opens. */
  readonly needs: readonly RunStep[];
}

const ROWS: readonly RowSpec[] = [
  { key: "max_projection", label: "Max projection", kind: "step", images: "stacks", needs: [] },
  { key: "sharpen", label: "Sharpen", kind: "step", images: ["detection"], needs: [] },
  { key: "estimate", label: "Estimate", kind: "step", images: ["alignment"], needs: [] },
  { key: "positions", label: "Review positions", kind: "positions", images: ["alignment"], needs: ["estimate"] },
  { key: "align", label: "Align", kind: "step", images: ["alignment"], needs: ["estimate"] },
  { key: "review", label: "Review alignment", kind: "review", images: ["alignment"], needs: ["align"] },
  { key: "detect", label: "Detect", kind: "step", images: ["detection"], needs: [] },
  { key: "count", label: "Count", kind: "step", images: [], needs: ["align", "detect"] },
];

/** The steps that need the detection images: in a project that has none they are not run. */
const OF_DETECTION: readonly string[] = ["sharpen", "detect", "count"];

function isRunStep(key: string): key is RunStep {
  return RUN_STEPS.some((step) => step === key);
}

/** The name of a step as its row reads. */
export function stepLabel(step: RunStep): string {
  return ROWS.find((row) => row.key === step)?.label ?? step;
}

/** The hash of the review of the positions of a project. */
export function positionsHash(folder: string): string {
  return `#positions/${encodeURIComponent(folder)}`;
}

function reviewText(review: ReviewCount): string {
  const accepted = `${String(review.accepted)} / ${String(review.total)} accepted`;
  return review.flagged > 0 ? `${accepted} · ${String(review.flagged)} flagged` : accepted;
}

/**
 * The rows of the steps of a project.
 *
 * @remarks A row is locked while a step it reads from is done for no section,
 * and a step that reads images of which some are stacks while a stack is not
 * projected. While a step runs no row offers to run another or to change
 * settings. A max projection that applies to no section has no row; a step
 * that needs detection images tells that the project has none. A review needs
 * the user from its first section to show until every one of them is accepted
 * or flagged; that of the positions only until every section it shows is
 * aligned.
 *
 * @param running - The step under way in the project; null when none is.
 * @param last - What the step run last did, which its row tells.
 * @param stacks - The images of the project of which some are stacks.
 */
export function rowsOf(
  folder: string,
  status: ProjectStatus,
  running: Running | null,
  last: LastRun | null = null,
  stacks: readonly StepImage[] = [],
): readonly StepRow[] {
  const counts = new Map(status.steps.map((step) => [step.step, step]));
  const open = (spec: RowSpec): boolean => status.sectionCount > 0 && spec.needs.every((step) => (counts.get(step)?.done ?? 0) > 0);
  const detection = counts.get("detect")?.total !== 0;
  const projection = counts.get("max_projection");
  const unprojected = projection !== undefined && projection.done < projection.total;
  const waits = (spec: RowSpec): boolean => unprojected && spec.images !== "stacks" && spec.images.some((image) => stacks.includes(image));
  const detected = (counts.get("detect")?.done ?? 0) + (status.due.get("detect")?.size ?? 0) > 0;
  return ROWS.filter((spec) => spec.key !== "max_projection" || counts.get(spec.key)?.total !== 0).map((spec): StepRow => {
    const row = (state: RowState, count: string, action: RowAction | null): StepRow => ({
      key: spec.key,
      label: spec.label,
      images: spec.images === "stacks" ? stacks : spec.images,
      state,
      mark: MARKS[state],
      count,
      action: running === null ? action : null,
      settings: running === null && state !== "absent" && isSettingsStep(spec.key) ? spec.key : null,
      review: spec.key === "detect" && detected ? detectionsHash(folder) : null,
    });
    if (!detection && OF_DETECTION.includes(spec.key)) {
      return row("absent", NO_DETECTION_IMAGES, null);
    }
    if (spec.kind === "review" || spec.kind === "positions") {
      const href = spec.kind === "review" ? alignmentHash(folder) : positionsHash(folder);
      const review = spec.kind === "review" ? status.reviews.alignment : status.reviews.positions;
      if (!open(spec)) {
        return row("locked", "", null);
      }
      const reviewed = review.total > 0 && review.accepted + review.flagged >= review.total;
      // A position the align step has used has nothing left to wait for.
      const passed = spec.kind === "positions" && review.total > 0 && (counts.get("align")?.done ?? 0) >= review.total;
      return row(reviewed ? "done" : passed ? "ready" : "needs", reviewText(review), { kind: "link", href });
    }
    if (!isRunStep(spec.key)) {
      return row("locked", "", null);
    }
    const counted = counts.get(spec.key);
    const total = counted?.total ?? status.sectionCount;
    const nothingLeft = last?.step === spec.key && last.done === 0 && last.skipped > 0;
    const count = counted === undefined ? "" : `${String(counted.done)} / ${String(total)}${nothingLeft ? " · already done" : ""}`;
    if (running?.step === spec.key) {
      return row(running.started ? "running" : "queued", count, null);
    }
    if (!open(spec) || waits(spec)) {
      return row("locked", count, null);
    }
    const action: RowAction = { kind: "run", step: spec.key };
    if (counted !== undefined && counted.failed > 0) {
      return row("failed", `${String(counted.failed)} failed`, action);
    }
    if (counted !== undefined && total > 0 && counted.done >= total) {
      return row("done", count, action);
    }
    return row(OPTIONAL_STEPS.includes(spec.key) ? "optional" : "ready", count, action);
  });
}

/**
 * The row the banner leads to: the first step that is ready to run, or the
 * first review that needs the user. An optional step is never it. A step that
 * ran to its end in this window with no section failed is passed over, since
 * it may leave sections it has nothing to do for.
 */
export function nextRow(rows: readonly StepRow[], settled: ReadonlySet<RunStep>): StepRow | null {
  for (const row of rows) {
    if (row.state === "needs" || (row.state === "ready" && row.action?.kind === "run" && !settled.has(row.action.step))) {
      return row;
    }
  }
  return null;
}

/**
 * A run after a report of the server: the first report says the server took
 * it up, one that names another section or count begins that section, and one
 * that names the same tells the stage its work is at.
 */
export function runAfter<R extends Reported>(running: R, progress: JobProgress, now: number): R {
  if (progress.started) {
    return { ...running, started: true, since: now };
  }
  if (running.started && progress.section !== null && progress.section === running.section && progress.current === running.current) {
    return { ...running, total: progress.total, stage: progress.message };
  }
  return { ...running, started: true, current: progress.current, total: progress.total, section: progress.section, stage: null, since: now };
}

const DOING: Readonly<Record<RunStep, string>> = {
  max_projection: "Projecting",
  sharpen: "Sharpening",
  estimate: "Estimating",
  align: "Aligning",
  detect: "Detecting",
  count: "Counting",
};

/** What the banner tells of a step under way: what is done, which section of how many, and its name. */
export function runText(running: Running, cancelling = false): string {
  if (cancelling) {
    return `${stepLabel(running.step)} · Cancelling`;
  }
  if (!running.started) {
    return `${stepLabel(running.step)} · Queued`;
  }
  if (running.section === null) {
    return DOING[running.step];
  }
  return `${DOING[running.step]} ${String(Math.min(running.current + 1, running.total))} / ${String(running.total)} · ${running.section}`;
}

/** The stage the section under way is at, and how long it has been worked on. */
export function runDetail(running: Running, now: number): string {
  if (!running.started) {
    return "";
  }
  const elapsed = formatElapsed(now - running.since);
  return running.stage === null ? elapsed : `${running.stage} · ${elapsed}`;
}

/** The share of the sections a run is through, from 0 to 1; null while it cannot be told. */
export function runFraction(running: Running): number | null {
  return running.started && running.total > 0 ? Math.min(1, running.current / running.total) : null;
}

const NO_REASON = "The step failed for this section";

/** The sections a run failed for, by name, each with the reason the server gave. */
export function failedSections(result: unknown): readonly FailedSection[] {
  const sections = isRecord(result) ? result["sections"] : null;
  if (!Array.isArray(sections)) {
    return [];
  }
  const failed: FailedSection[] = [];
  for (const told of sections) {
    if (isRecord(told) && told["outcome"] === "failed" && typeof told["section"] === "string") {
      const error = told["error"];
      failed.push({ section: told["section"], error: typeof error === "string" && error !== "" ? error : NO_REASON });
    }
  }
  return failed;
}

/** Why a run did nothing at all, in the sentence of the server; null when it ran. */
export function runError(result: unknown): string | null {
  if (!isRecord(result) || result["success"] !== false) {
    return null;
  }
  const errors = result["errors"];
  const first: unknown = Array.isArray(errors) ? errors[0] : null;
  return typeof first === "string" && first !== "" ? first : "The step could not run";
}

/** How many sections failed, in words. */
export function failedText(count: number): string {
  return `${String(count)} ${count === 1 ? "section" : "sections"} failed`;
}
