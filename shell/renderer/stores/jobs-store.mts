import { createStore, type StoreApi } from "zustand/vanilla";

import type { InvokeOutcome, JobHandle, Params, RunMethod, ShellApi } from "../../api.mjs";
import { runAfter, type Reported } from "../run-model.mjs";
import { CANCELLED_CODE } from "../section-model.mjs";

/** How many runs that ended are kept beside the ones under way. */
const RECENT_LIMIT = 50;

/**
 * One run the window started, with how far it is. `since` is when the section
 * it is at was begun, by the clock of the window.
 */
export interface Job extends Reported {
  readonly id: string;
  readonly method: RunMethod;
  readonly params: Params | undefined;
  /** When the run was asked for. */
  readonly askedAt: number;
  /** True from the moment the user asked for it to stop until it has ended. */
  readonly cancelling: boolean;
  /** How the run ended; null while it is under way. */
  readonly outcome: InvokeOutcome | null;
  readonly endedAt: number | null;
}

/** The runs of the window: those under way and the most recent that ended, oldest first. */
export interface JobsState {
  readonly jobs: readonly Job[];
  /** Start a run and keep track of it; the handle is that of the run. */
  start(method: RunMethod, params?: Params): JobHandle;
  /** Ask for the run of an id to be stopped. */
  cancel(id: string): void;
}

/** The store of the runs under way and of the last ones that ended. */
export type JobsStore = StoreApi<JobsState>;

/** Whether a run has not ended yet. */
export function isActive(job: Job): boolean {
  return job.outcome === null;
}

/** Whether a run ended because it was stopped. */
export function wasCancelled(job: Job): boolean {
  return job.outcome !== null && !job.outcome.ok && job.outcome.error.code === CANCELLED_CODE;
}

/** The runs under way, oldest first. */
export function activeJobs(state: JobsState): readonly Job[] {
  return state.jobs.filter(isActive);
}

/**
 * Make the store of the runs. Every run of the window is started here, so
 * that any view can show it and stop it.
 *
 * @param now - The time in milliseconds; that of the system when left out.
 */
export function createJobsStore(shell: Pick<ShellApi, "run">, now: () => number = Date.now): JobsStore {
  const handles = new Map<string, JobHandle>();

  return createStore<JobsState>()((set, get) => {
    function change(id: string, after: (job: Job) => Job): void {
      set({ jobs: get().jobs.map((job) => (job.id === id ? after(job) : job)) });
    }

    function cancel(id: string): void {
      const handle = handles.get(id);
      if (handle !== undefined) {
        change(id, (job) => ({ ...job, cancelling: true }));
        handle.cancel();
      }
    }

    return {
      jobs: [],
      cancel,
      start(method, params) {
        const handle = shell.run(method, params);
        const { id } = handle;
        const at = now();
        const job: Job = {
          id,
          method,
          params,
          askedAt: at,
          cancelling: false,
          outcome: null,
          endedAt: null,
          started: false,
          current: 0,
          total: 0,
          section: null,
          stage: null,
          since: at,
        };
        handles.set(id, handle);
        const ended = get().jobs.filter((kept) => !isActive(kept));
        const dropped = new Set(ended.slice(0, Math.max(0, ended.length - RECENT_LIMIT + 1)).map((kept) => kept.id));
        set({ jobs: [...get().jobs.filter((kept) => !dropped.has(kept.id)), job] });
        handle.onProgress((progress) => {
          change(id, (before) => runAfter(before, progress, now()));
        });
        void handle.done.then((outcome) => {
          handles.delete(id);
          change(id, (before) => ({ ...before, cancelling: false, outcome, endedAt: now() }));
        });
        return { ...handle, cancel: () => cancel(id) };
      },
    };
  });
}
