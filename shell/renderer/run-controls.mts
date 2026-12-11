import type { ShellApi } from "../api.mjs";
import { actionBanner, button, noteBanner, panel, progressBanner, setupNeededBanner, statusMark, type ProgressBanner } from "./components.mjs";
import { el } from "./dom.mjs";
import { failureSentence } from "./failure.mjs";
import type { ProjectStatus } from "./projects-model.mjs";
import {
  STEP_METHODS,
  failedSections,
  failedText,
  lastRun,
  nextRow,
  queued,
  rowsOf,
  runAfter,
  runDetail,
  runError,
  runFraction,
  runText,
  stepLabel,
  type FailedSection,
  type LastRun,
  type RunStep,
  type Running,
  type StepImage,
  type StepRow,
} from "./run-model.mjs";
import { IMAGE_MARKS, isSuperseded } from "./section-model.mjs";

export interface RunControlsOptions {
  /** Where the one banner of the screen goes. */
  readonly bannerSlot: HTMLElement;
  /** Called with the section a running step is at, and with null once the run ended. */
  onSection(stem: string | null): void;
  /** Read the project again: a section of a run ended, or the run did. */
  reload(folder: string): void;
}

export interface RunControls {
  /** The rows of the steps. */
  readonly steps: HTMLElement;
  /** The sections the last run failed for; hidden while there is none. */
  readonly failures: HTMLElement;
  /** Show the steps of the project of a folder as its status tells them. */
  show(folder: string, status: ProjectStatus, stacks: readonly StepImage[]): void;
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
  /** True when the run was stopped by the user. */
  readonly cancelled: boolean;
}

const NOT_RUN = "The step could not run";
/** How often at most the project is read again while a step goes from section to section. */
const RELOAD_EVERY_MS = 2_000;

/**
 * The steps of a project with what runs them: one row for each, one banner
 * with the one thing to do next, and the sections a run failed for. One step
 * runs at a time; a step run again does only what remains of it, which the
 * server decides.
 */
export function createRunControls(shell: ShellApi, options: RunControlsOptions): RunControls {
  let shown: { readonly folder: string; readonly status: ProjectStatus; readonly stacks: readonly StepImage[] } | null = null;
  let running: (Running & { readonly folder: string }) | null = null;
  /** True from the press of Cancel until the run has ended. */
  let cancelling = false;
  let outcome: Outcome | null = null;
  let progress: ProgressBanner | null = null;
  let lacking: HTMLElement | null = null;
  let last: (LastRun & { readonly folder: string }) | null = null;
  let ticking: ReturnType<typeof setInterval> | null = null;
  let reloaded = 0;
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
      el("span", { class: "step__images" }, ...row.images.map((image) => el("span", { class: "image-list__mark" }, IMAGE_MARKS[image]))),
      el("span", { class: "step__count" }, row.count),
      action,
    );
  }

  function tell(): void {
    if (running !== null) {
      if (cancelling) {
        progress?.taken();
      }
      progress?.update(runText(running, cancelling), runFraction(running), runDetail(running, Date.now()));
    }
  }

  function cancel(): void {
    if (running !== null && !cancelling) {
      cancelling = true;
      tell();
      void shell.invoke("shell.cancel", { method: STEP_METHODS[running.step] });
    }
  }

  function banner(rows: readonly StepRow[], folder: string): HTMLElement | null {
    if (running?.folder === folder) {
      progress ??= progressBanner({ label: "Cancel", variant: "quiet", onPress: cancel });
      tell();
      return progress.element;
    }
    progress = null;
    if (lacking !== null) {
      return lacking;
    }
    if (outcome?.folder === folder) {
      const { step, failed, error, cancelled } = outcome;
      if (error !== null) {
        return noteBanner("fail", error);
      }
      if ((cancelled || failed.length > 0) && running === null) {
        return actionBanner({
          tone: cancelled ? "warn" : "fail",
          text: `${stepLabel(step)} · ${cancelled ? "Cancelled" : failedText(failed.length)}`,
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
    // A step that ran to its end and has sections to do again since is no longer passed over.
    const due = shown?.status.due;
    const next = nextRow(rows, new Set([...(settled.get(folder) ?? [])].filter((step) => (due?.get(step)?.size ?? 0) === 0)));
    if (next?.action?.kind === "link") {
      const { href } = next.action;
      return actionBanner({
        tone: "warn",
        text: next.label,
        action: {
          label: "Open",
          variant: "primary",
          onPress: () => {
            window.location.hash = href;
          },
        },
      });
    }
    if (next?.action?.kind !== "run") {
      return null;
    }
    const { step } = next.action;
    return actionBanner({
      tone: "good",
      text: next.label,
      action: {
        label: "Run next step",
        variant: "primary",
        onPress: () => {
          void run(step);
        },
      },
    });
  }

  function render(): void {
    if (shown === null) {
      return;
    }
    const { folder, status, stacks } = shown;
    const rows = rowsOf(folder, status, running, last?.folder === folder ? last : null, stacks);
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
    running = { ...queued(step, Date.now()), folder };
    outcome = null;
    last = null;
    render();
    // The time a section has been worked on moves on between the reports of the server.
    ticking = setInterval(() => {
      if (shown?.folder === running?.folder) {
        tell();
      }
    }, 1_000);
    const answer = await shell.invoke(STEP_METHODS[step], { project: folder });
    clearInterval(ticking);
    running = null;
    cancelling = false;
    options.onSection(null);
    if (answer.ok) {
      last = { ...lastRun(step, answer.result), folder };
      const failed = failedSections(answer.result);
      const error = runError(answer.result);
      outcome = { folder, step, failed, error: failed.length > 0 ? null : error, cancelled: false };
      if (failed.length === 0 && error === null) {
        settled.set(folder, (settled.get(folder) ?? new Set<RunStep>()).add(step));
      }
    } else {
      const cancelled = isSuperseded(answer);
      outcome = { folder, step, failed: [], error: cancelled ? null : failureSentence(answer.error, NOT_RUN), cancelled };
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
    const now = Date.now();
    running = { ...runAfter(before, told, now), folder: before.folder };
    if (shown?.folder !== running.folder) {
      return;
    }
    if (running.section !== null && running.section !== before.section) {
      options.onSection(running.section);
      // The section before this one has ended, and the project says how.
      if (before.section !== null && now - reloaded >= RELOAD_EVERY_MS) {
        reloaded = now;
        options.reload(running.folder);
      }
    }
    if (before.started) {
      tell();
    } else {
      render();
    }
  });

  return {
    steps,
    failures,
    show(folder, status, stacks) {
      shown = { folder, status, stacks };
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
