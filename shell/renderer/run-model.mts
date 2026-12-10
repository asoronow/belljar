import type { Progress, StepMethod } from "../api.mjs";
import { alignmentHash } from "./alignment-model.mjs";
import { isRecord } from "./json.mjs";
import type { ProjectStatus } from "./projects-model.mjs";
import type { Mark } from "./setup-model.mjs";

/** The steps the window runs, in the order they are run. */
export const RUN_STEPS = ["max_projection", "sharpen", "estimate", "align", "detect", "count", "collate"] as const;
export type RunStep = (typeof RUN_STEPS)[number];

export const STEP_METHODS: Readonly<Record<RunStep, StepMethod>> = {
  max_projection: "pipeline.max_projection",
  sharpen: "pipeline.sharpen",
  estimate: "pipeline.estimate",
  align: "pipeline.align",
  detect: "pipeline.detect",
  count: "pipeline.count",
  collate: "pipeline.collate",
};

export type RowState = "done" | "ready" | "queued" | "running" | "failed" | "locked";

export type RowAction =
  | { readonly kind: "run"; readonly step: RunStep }
  | { readonly kind: "link"; readonly href: string };

/** One row of the steps of a project: a step to run, or a review to open. */
export interface StepRow {
  readonly key: string;
  readonly label: string;
  readonly state: RowState;
  readonly mark: Mark;
  /** How far the step is, in a few characters; empty where nothing is counted. */
  readonly count: string;
  readonly action: RowAction | null;
}

/** A step the window asked for and that is not answered yet. */
export interface Running {
  readonly step: RunStep;
  /** False while the step waits behind another job of the server. */
  readonly started: boolean;
  readonly current: number;
  readonly total: number;
  readonly section: string | null;
}

export interface FailedSection {
  readonly section: string;
  readonly error: string;
}

const MARKS: Readonly<Record<RowState, Mark>> = {
  done: { tone: "good", icon: "check", word: "DONE" },
  ready: { tone: "plain", icon: "ring", word: "READY" },
  queued: { tone: "plain", icon: "busy", word: "QUEUED" },
  running: { tone: "run", icon: "busy", word: "RUNNING" },
  failed: { tone: "fail", icon: "cross", word: "FAILED" },
  locked: { tone: "plain", icon: "lock", word: "LOCKED" },
};

interface RowSpec {
  readonly key: string;
  readonly label: string;
  readonly kind: "step" | "positions" | "review";
  /** The steps of which one section at least must be done before this row opens. */
  readonly needs: readonly RunStep[];
}

const ROWS: readonly RowSpec[] = [
  { key: "max_projection", label: "Max projection", kind: "step", needs: [] },
  { key: "sharpen", label: "Sharpen", kind: "step", needs: [] },
  { key: "estimate", label: "Estimate", kind: "step", needs: [] },
  { key: "positions", label: "Review positions", kind: "positions", needs: ["estimate"] },
  { key: "align", label: "Align", kind: "step", needs: ["estimate"] },
  { key: "review", label: "Review alignment", kind: "review", needs: ["align"] },
  { key: "detect", label: "Detect", kind: "step", needs: [] },
  { key: "count", label: "Count", kind: "step", needs: ["align", "detect"] },
  { key: "collate", label: "Collate", kind: "step", needs: ["count"] },
];

function isRunStep(key: string): key is RunStep {
  return RUN_STEPS.some((step) => step === key);
}

export function stepLabel(step: RunStep): string {
  return ROWS.find((row) => row.key === step)?.label ?? step;
}

export function positionsHash(folder: string): string {
  return `#positions/${encodeURIComponent(folder)}`;
}

/**
 * The rows of the steps of a project. A row is locked while a step it reads
 * from is done for no section. While a step runs no other can be started, so
 * no row offers to.
 */
export function rowsOf(folder: string, status: ProjectStatus, running: Running | null): readonly StepRow[] {
  const counts = new Map(status.steps.map((step) => [step.step, step]));
  const total = status.sectionCount;
  const open = (spec: RowSpec): boolean => total > 0 && spec.needs.every((step) => (counts.get(step)?.done ?? 0) > 0);
  return ROWS.map((spec): StepRow => {
    const row = (state: RowState, count: string, action: RowAction | null): StepRow => ({
      key: spec.key,
      label: spec.label,
      state,
      mark: MARKS[state],
      count,
      action: running === null ? action : null,
    });
    if (spec.kind === "review" || spec.kind === "positions") {
      const href = spec.kind === "review" ? alignmentHash(folder) : positionsHash(folder);
      return open(spec) ? row("ready", "", { kind: "link", href }) : row("locked", "", null);
    }
    if (!isRunStep(spec.key)) {
      return row("locked", "", null);
    }
    const counted = counts.get(spec.key);
    const count = counted === undefined ? "" : `${String(counted.done)} / ${String(total)}`;
    if (running?.step === spec.key) {
      return row(running.started ? "running" : "queued", count, null);
    }
    if (!open(spec)) {
      return row("locked", count, null);
    }
    const action: RowAction = { kind: "run", step: spec.key };
    if (counted !== undefined && counted.failed > 0) {
      return row("failed", `${String(counted.failed)} failed`, action);
    }
    return row(counted !== undefined && counted.done >= total ? "done" : "ready", count, action);
  });
}

/**
 * The step "Run next step" starts: the first that is ready. A step that ran
 * to its end in this window with no section failed is passed over, since it
 * may leave sections it has nothing to do for.
 */
export function nextStep(rows: readonly StepRow[], settled: ReadonlySet<RunStep>): RunStep | null {
  for (const row of rows) {
    if (row.state === "ready" && row.action?.kind === "run" && !settled.has(row.action.step)) {
      return row.action.step;
    }
  }
  return null;
}

/** A step after a report of the server: the first report says it was taken up. */
export function runAfter(running: Running, progress: Progress): Running {
  if (progress.started) {
    return { ...running, started: true };
  }
  return { step: running.step, started: true, current: progress.current, total: progress.total, section: progress.section };
}

/** What the banner tells of a step under way: its name, and the section it is at. */
export function runText(running: Running): string {
  const label = stepLabel(running.step);
  if (!running.started) {
    return `${label} · Queued`;
  }
  return running.section === null ? label : `${label} · ${running.section}`;
}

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

export function failedText(count: number): string {
  return `${String(count)} ${count === 1 ? "section" : "sections"} failed`;
}
