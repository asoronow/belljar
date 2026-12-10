import type { ShellApi } from "../api.mjs";
import { actionBanner, button, noteBanner, panel, progressBanner, setupNeededBanner, statusMark, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import type { ProjectStatus } from "./projects-model.mjs";
import {
  STEP_METHODS,
  failedSections,
  failedText,
  nextStep,
  rowsOf,
  runAfter,
  runError,
  runFraction,
  runText,
  stepLabel,
  type FailedSection,
  type RunStep,
  type Running,
  type StepRow,
} from "./run-model.mjs";
import { isSuperseded } from "./section-model.mjs";

export interface RunControlsOptions {
  /** Where the one banner of the screen goes. */
  readonly bannerSlot: HTMLElement;
  /** Called with the section a running step is at. */
  onSection(stem: string): void;
  /** Read the project again, after a run ended. */
  reload(folder: string): void;
}

export interface RunControls {
  /** The rows of the steps. */
  readonly steps: HTMLElement;
  /** The sections the last run failed for; hidden while there is none. */
  readonly failures: HTMLElement;
  /** Show the steps of the project of a folder as its status tells them. */
  show(folder: string, status: ProjectStatus): void;
  /** Show nothing: the project is being read, or the screen was left. */
  clear(): void;
  /** Tell whether the app lacks something it needs to run: the banner then leads to Setup, and no step is run. */
  setupNeeded(needed: boolean): void;
}

interface Outcome {
  readonly folder: string;
  readonly step: RunStep;
  readonly failed: readonly FailedSection[];
  readonly error: string | null;
}

const NOT_RUN = "The step could not run";

/**
 * The steps of a project with what runs them: one row for each, one banner
 * with the one thing to do next, and the sections a run failed for. One step
 * runs at a time; a step run again does only what remains of it, which the
 * server decides.
 */
export function createRunControls(shell: ShellApi, options: RunControlsOptions): RunControls {
  let shown: { readonly folder: string; readonly status: ProjectStatus } | null = null;
  let running: (Running & { readonly folder: string }) | null = null;
  let outcome: Outcome | null = null;
  let progress: ProgressBanner | null = null;
  let lacking: HTMLElement | null = null;
  /** The steps that ran to their end in this window with no section failed, by folder. */
  const settled = new Map<string, Set<RunStep>>();

  const steps = el("ol", { class: "steps", "aria-label": "Steps" });
  const failedList = el("ul", { class: "failures" });
  const failures = panel({ heading: "FAILED", headingId: "project-failed" }, failedList);
  failures.hidden = true;

  function rowElement(row: StepRow): HTMLElement {
    let action: HTMLElement | null = null;
    if (row.action?.kind === "run") {
      const { step } = row.action;
      action = button({
        label: row.state === "failed" ? "Run again" : "Run",
        variant: "quiet",
        onPress: () => {
          void run(step);
        },
      });
      action.setAttribute("aria-label", `${row.state === "failed" ? "Run again" : "Run"}: ${row.label}`);
    } else if (row.action?.kind === "link") {
      action = el("a", { class: "button button--quiet", href: row.action.href, "aria-label": `Open: ${row.label}` }, "Open");
    }
    return el(
      "li",
      { class: "step", "data-tone": row.mark.tone, "data-state": row.state },
      statusMark(row.mark, "bare"),
      el("span", { class: "step__name" }, row.label),
      el("span", { class: "step__count" }, row.count),
      action,
    );
  }

  function cancel(): void {
    if (running !== null) {
      void shell.invoke("shell.cancel", { method: STEP_METHODS[running.step] });
    }
  }

  function banner(rows: readonly StepRow[], folder: string): HTMLElement | null {
    if (running?.folder === folder) {
      progress ??= progressBanner({ label: "Cancel", variant: "quiet", onPress: cancel });
      progress.update(runText(running), runFraction(running));
      return progress.element;
    }
    progress = null;
    if (lacking !== null) {
      return lacking;
    }
    if (outcome?.folder === folder) {
      const { step, failed, error } = outcome;
      if (error !== null) {
        return noteBanner("fail", error);
      }
      if (failed.length > 0 && running === null) {
        return actionBanner({
          tone: "fail",
          text: `${stepLabel(step)} · ${failedText(failed.length)}`,
          action: {
            label: "Run again",
            variant: "primary",
            onPress: () => {
              void run(step);
            },
          },
        });
      }
    }
    const next = nextStep(rows, settled.get(folder) ?? new Set());
    if (next === null) {
      return null;
    }
    return actionBanner({
      tone: "good",
      text: stepLabel(next),
      action: {
        label: "Run next step",
        variant: "primary",
        onPress: () => {
          void run(next);
        },
      },
    });
  }

  function render(): void {
    if (shown === null) {
      return;
    }
    const { folder, status } = shown;
    const rows = rowsOf(folder, status, running);
    steps.replaceChildren(...rows.map(rowElement));
    const told = banner(rows, folder);
    if (told === null) {
      options.bannerSlot.replaceChildren();
    } else if (options.bannerSlot.firstChild !== told) {
      options.bannerSlot.replaceChildren(told);
    }
    const failed = outcome?.folder === folder && running?.folder !== folder ? outcome.failed : [];
    failedList.replaceChildren(
      ...failed.map((section) =>
        el(
          "li",
          { class: "failures__row" },
          el("span", { class: "failures__name" }, section.section),
          el("span", { class: "failures__reason" }, section.error),
        ),
      ),
    );
    failures.hidden = failed.length === 0;
  }

  async function run(step: RunStep): Promise<void> {
    if (running !== null || shown === null || lacking !== null) {
      return;
    }
    const { folder } = shown;
    running = { folder, step, started: false, current: 0, total: 0, section: null };
    outcome = null;
    render();
    const answer = await shell.invoke(STEP_METHODS[step], { project: folder });
    running = null;
    if (answer.ok) {
      const failed = failedSections(answer.result);
      const error = runError(answer.result);
      outcome = { folder, step, failed, error: failed.length > 0 ? null : error };
      if (failed.length === 0 && error === null) {
        settled.set(folder, (settled.get(folder) ?? new Set<RunStep>()).add(step));
      }
    } else if (!isSuperseded(answer)) {
      outcome = { folder, step, failed: [], error: failureSentence(answer.error, NOT_RUN) };
    }
    render();
    if (shown?.folder === folder) {
      options.reload(folder);
    }
  }

  shell.onProgress((told) => {
    if (running === null || told.method !== STEP_METHODS[running.step]) {
      return;
    }
    const before = running;
    running = { ...runAfter(before, told), folder: before.folder };
    if (shown?.folder !== running.folder) {
      return;
    }
    if (running.section !== null && running.section !== before.section) {
      options.onSection(running.section);
    }
    if (before.started) {
      progress?.update(runText(running), runFraction(running));
    } else {
      render();
    }
  });

  return {
    steps,
    failures,
    show(folder, status) {
      shown = { folder, status };
      render();
    },
    clear() {
      shown = null;
      progress = null;
      steps.replaceChildren();
      failedList.replaceChildren();
      failures.hidden = true;
    },
    setupNeeded(needed) {
      if ((lacking !== null) !== needed) {
        lacking = needed ? setupNeededBanner() : null;
        render();
      }
    },
  };
}
