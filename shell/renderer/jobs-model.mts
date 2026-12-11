import type { RunMethod, StepMethod } from "../api.mjs";
import { failureSentence } from "./failure.mjs";
import {
  RUN_STEPS,
  failedSections,
  failedText,
  lastRun,
  runDetail,
  runError,
  runFraction,
  runText,
  stepLabel,
  stepMethod,
  type FailedSection,
  type LastRun,
  type RunStep,
  type Running,
} from "./run-model.mjs";
import { formatElapsed } from "./setup-model.mjs";
import { isActive, wasCancelled, type Job } from "./stores/jobs-store.mjs";

/** What the runs that are not steps are called while they are under way. */
const TITLES: Readonly<Record<Exclude<RunMethod, StepMethod>, string>> = {
  "models.fetch": "Downloading models",
  "atlas.fetch": "Downloading atlas",
  "project.create": "Creating project",
  "project.import_legacy": "Importing project",
  "view.build_tiles": "Preparing images",
  "shell.buildEnvironment": "Setting up",
};

function isStepMethod(method: RunMethod): method is StepMethod {
  return method.startsWith("pipeline.");
}

/** The step a run is of; null for a run that is none. */
export function stepOf(method: RunMethod): RunStep | null {
  return RUN_STEPS.find((step) => stepMethod(step) === method) ?? null;
}

/**
 * Whether a run under way reads or writes the project of a folder.
 *
 * @remarks The building of its tiles is not counted: nobody asked for it, and
 * it is stopped when the project is deleted.
 */
export function runsIn(jobs: readonly Job[], folder: string): boolean {
  return jobs.some((job) => isActive(job) && job.method !== "view.build_tiles" && (job.params?.["project"] ?? job.params?.["folder"]) === folder);
}

function runningOf(job: Job, step: RunStep): Running {
  return { step, started: job.started, current: job.current, total: job.total, section: job.section, stage: job.stage, since: job.since };
}

/** How far a run is, in words and as a share. */
export interface RunProgress {
  /** What is being done, to which section of how many. */
  readonly text: string;
  /** The stage the section is at and how long it has been worked on. */
  readonly detail: string;
  /** The share of the work done, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

/** What is told of a run under way: the step and its section of how many, the stage and the time, and its share. */
export function activityOf(job: Job, now: number): RunProgress {
  const step = stepOf(job.method);
  if (step !== null) {
    const running = runningOf(job, step);
    return { text: runText(running, job.cancelling), detail: runDetail(running, now), fraction: runFraction(running) };
  }
  const title = isStepMethod(job.method) ? job.method : TITLES[job.method];
  const at = job.section === null || job.total === 0 ? title : `${title} ${String(Math.min(job.current + 1, job.total))} / ${String(job.total)} · ${job.section}`;
  return {
    text: job.cancelling ? `${title} · Cancelling` : at,
    detail: formatElapsed(now - job.askedAt),
    fraction: job.total > 0 ? Math.min(1, job.current / job.total) : null,
  };
}

/** How the last run of a step in a project ended. */
export interface StepOutcome {
  readonly step: RunStep;
  readonly failed: readonly FailedSection[];
  /** Why the run did nothing at all; null when it ran, or was stopped. */
  readonly error: string | null;
  /** True when the run was stopped by the user. */
  readonly cancelled: boolean;
}

/** What the runs of the window say of the steps of one project. */
export interface ProjectRuns {
  /** The step under way, with the run it is. */
  readonly running: (Running & { readonly id: string; readonly cancelling: boolean }) | null;
  /** How the step run last ended; null when none ended, or while one runs. */
  readonly outcome: StepOutcome | null;
  /** What the step run last did, for its row to tell. */
  readonly last: LastRun | null;
  /** The steps that ran to their end with no section failed. */
  readonly settled: ReadonlySet<RunStep>;
}

const NOT_RUN = "The step could not run";

/** Read the steps of the project of a folder from the runs of the window. */
export function projectRuns(jobs: readonly Job[], folder: string): ProjectRuns {
  let running: ProjectRuns["running"] = null;
  let outcome: StepOutcome | null = null;
  let last: LastRun | null = null;
  const settled = new Set<RunStep>();
  for (const job of jobs) {
    const step = stepOf(job.method);
    if (step === null || job.params?.["project"] !== folder) {
      continue;
    }
    if (isActive(job)) {
      running ??= { ...runningOf(job, step), id: job.id, cancelling: job.cancelling };
      continue;
    }
    if (job.outcome === null) {
      continue;
    }
    if (job.outcome.ok) {
      const failed = failedSections(job.outcome.result);
      const error = runError(job.outcome.result);
      last = lastRun(step, job.outcome.result);
      outcome = { step, failed, error: failed.length > 0 ? null : error, cancelled: false };
      if (failed.length === 0 && error === null) {
        settled.add(step);
      }
    } else {
      const cancelled = wasCancelled(job);
      last = null;
      outcome = { step, failed: [], error: cancelled ? null : failureSentence(job.outcome.error, NOT_RUN), cancelled };
    }
  }
  return running === null ? { running, outcome, last, settled } : { running, outcome: null, last: null, settled };
}

/** The words of a banner for a step that ended with something to tell. */
export function outcomeTitle(outcome: StepOutcome): string {
  return `${stepLabel(outcome.step)} · ${outcome.cancelled ? "Cancelled" : failedText(outcome.failed.length)}`;
}
