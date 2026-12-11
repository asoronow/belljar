import { createStore, type StoreApi } from "zustand/vanilla";

import type { CallMethod, InvokeOutcome, JobHandle, JobProgress, Params, RunMethod, ShellApi } from "../../api.mjs";
import {
  INITIAL_ATLASES,
  atlasRows,
  atlasesAfter,
  nextDownload,
  parseAgeRanges,
  type AgeRange,
  type AtlasEvent,
  type AtlasRow,
  type AtlasesState,
  type DownloadEnd,
  type RowAction,
} from "../atlases-model.mjs";
import { isSuperseded } from "../section-model.mjs";
import {
  INITIAL_SETUP,
  fetchSucceeded,
  fractionOf,
  missingIn,
  parseAtlasFiles,
  parseBuild,
  parseEnvironment,
  parseModelFiles,
  planOf,
  systemAfter,
  viewOf,
  type FileGroup,
  type Mark,
  type SetupState,
} from "../setup-model.mjs";

const FETCH_METHODS = { models: "models.fetch", atlas: "atlas.fetch" } as const;
const FETCH_ORDER: readonly FileGroup[] = ["atlas", "models"];
const BUILD_ENVIRONMENT = "shell.buildEnvironment";
const TICK_MS = 1_000;
const NOT_MADE: InvokeOutcome = { ok: false, error: { kind: "unavailable", code: null, message: "The request could not be made" } };

/** What the store of the setup is made with, beside the shell. */
export interface SetupOptions {
  /** Read the settings each time the server becomes ready; whether it told them. */
  loadSettings?(): Promise<boolean>;
  /** The time in milliseconds; that of the system when left out. */
  now?(): number;
}

/** What the app needs to run and how far it has it: the environment, the files, the atlases. */
export interface SetupStoreState {
  /** What the server and the main process told of the system, and the setup that runs. */
  readonly setup: SetupState;
  /** The atlases of the age ranges: on this machine, asked for, downloading. */
  readonly atlases: AtlasesState;
  /** Whether the server told its settings when it last became ready. */
  readonly settingsRead: boolean;
  /** The id of the run under way, a fetch or the build of the environment; null while none runs. */
  readonly runId: string | null;
  /**
   * Do everything that is missing, as one run: the environment, then the
   * atlas, then the models. A run that failed or was stopped is taken up
   * where it ended, since only what is still missing is done.
   */
  setUp(): void;
  /** Stop what runs, and set up again once it has stopped. */
  retry(): void;
  /** Stop the run. What it finished is kept. */
  stop(): void;
  /** Take note of the time, by which what runs is seen to move or to have stalled. */
  tick(): void;
  /** Take the one thing the row of an atlas offers. */
  atlasAction(range: AgeRange, action: RowAction): void;
  /** Ask the main process to start the server again. */
  restartServer(): void;
}

/** The store of the setup of the app. */
export type SetupStore = StoreApi<SetupStoreState>;

/** The rows of the atlases as the store has them. */
export function atlasRowsOf({ setup, atlases }: Pick<SetupStoreState, "setup" | "atlases">): AtlasRow[] {
  const { activity } = setup;
  const adult = activity?.group === "atlas" && activity.reported ? "downloading" : activity !== null || setup.fetchQueued ? "waiting" : "idle";
  return atlasRows(atlases, { serverReady: setup.server === "ready", adult });
}

/**
 * Make the store of the setup. It follows the server and the environment
 * from the moment it is made.
 *
 * @remarks The server runs one job at a time, so one fetch is sent at a time
 * from here: the files the banner asks for first, then the atlases asked for
 * in their rows, in the order they were asked for.
 */
export function createSetupStore(shell: ShellApi, options: SetupOptions = {}): SetupStore {
  const now = options.now ?? Date.now;
  let fetching = false;
  let again = false;
  /** The one run under way: a fetch, or the build of the environment. */
  let running: JobHandle | null = null;

  const store = createStore<SetupStoreState>()(() => ({
    setup: INITIAL_SETUP,
    atlases: INITIAL_ATLASES,
    settingsRead: false,
    runId: null,
    setUp,
    retry() {
      again = true;
      if (state().stopping) {
        return;
      }
      stop();
      if (!state().stopping) {
        ended();
      }
    },
    stop,
    tick() {
      if (state().run !== null || state().activity !== null || state().environment?.state === "building") {
        set({ now: now() });
      }
    },
    atlasAction(range, action) {
      if (action !== "cancel") {
        tell({ type: "ask", range });
        pump();
      } else if (store.getState().atlases.running?.range === range) {
        running?.cancel();
      } else {
        tell({ type: "withdraw", range });
      }
    },
    restartServer() {
      void invoke("shell.restartServer");
    },
  }));

  function state(): SetupState {
    return store.getState().setup;
  }

  function set(change: Partial<SetupState>): void {
    store.setState({ setup: { ...state(), ...change } });
  }

  function tell(event: AtlasEvent): void {
    store.setState({ atlases: atlasesAfter(store.getState().atlases, event) });
  }

  /** A request that could not even be made is answered as one the server was not there for. */
  async function invoke(method: CallMethod, params?: Params): Promise<InvokeOutcome> {
    try {
      return await shell.invoke(method, params);
    } catch {
      return NOT_MADE;
    }
  }

  /** Start a run and wait for its end; `onProgress` is told each of its reports. */
  async function runJob(method: RunMethod, params: Params | undefined, onProgress: (progress: JobProgress) => void): Promise<InvokeOutcome> {
    let job: JobHandle | null = null;
    try {
      job = shell.run(method, params);
      running = job;
      store.setState({ runId: job.id });
      job.onProgress(onProgress);
      return await job.done;
    } catch {
      return NOT_MADE;
    } finally {
      if (running === job) {
        running = null;
        store.setState({ runId: null });
      }
    }
  }

  async function loadSystem(): Promise<void> {
    const outcome = await invoke("system.status");
    set({ system: systemAfter(outcome, state().system) });
  }

  async function loadAtlas(): Promise<void> {
    const atlas = await invoke("atlas.status");
    if (!atlas.ok) {
      return;
    }
    const onDisk = parseAgeRanges(atlas.result);
    if (onDisk !== null) {
      tell({ type: "status", onDisk });
    }
    set({ atlas: parseAtlasFiles(atlas.result) ?? state().atlas });
  }

  async function loadSettings(): Promise<void> {
    const settingsRead = (await options.loadSettings?.()) ?? false;
    store.setState({ settingsRead });
  }

  async function load(): Promise<void> {
    const [models] = await Promise.all([invoke("models.status"), loadAtlas(), loadSettings()]);
    set({ models: models.ok ? parseModelFiles(models.result) : state().models });
    // Asked last: the first answer takes the server a few seconds, during which it reads nothing else.
    await loadSystem();
    carryOn();
    pump();
  }

  /** The run goes on to the files once the environment it built has told which are missing. */
  function carryOn(): void {
    if (state().run === null || state().environment?.state === "building" || state().activity !== null || state().fetchQueued) {
      return;
    }
    if (missingIn(state().atlas).length + missingIn(state().models).length > 0) {
      set({ fetchQueued: true });
    } else {
      set({ run: null });
    }
  }

  function ended(): void {
    if (again) {
      again = false;
      setUp();
    }
  }

  async function download(range: AgeRange): Promise<void> {
    tell({ type: "started", range });
    let end: DownloadEnd = "failed";
    try {
      const outcome = await runJob("atlas.fetch", { age_range: range }, (progress) => {
        tell({ type: "progress", fraction: fractionOf(progress.current, progress.total) });
      });
      end = outcome.ok ? (fetchSucceeded(outcome.result) ? "done" : "failed") : isSuperseded(outcome) ? "stopped" : "failed";
    } finally {
      tell({ type: "ended", range, end });
    }
    // What is on the disk says how every atlas stands, the stopped one too.
    await loadAtlas();
    await loadSystem();
  }

  async function fetchMissing(): Promise<void> {
    let failed = false;
    try {
      for (const group of FETCH_ORDER) {
        if (missingIn(state()[group]).length === 0) {
          continue;
        }
        set({ activity: { group, reported: false, fraction: null }, fetchQueued: false, fetchFailed: false, heard: now(), since: now(), now: now() });
        const outcome = await runJob(FETCH_METHODS[group], undefined, (progress) => {
          if (state().activity !== null) {
            const at = now();
            set({ activity: { group, reported: true, fraction: fractionOf(progress.current, progress.total) }, heard: at, now: at });
          }
        });
        if (!outcome.ok) {
          failed = !isSuperseded(outcome);
          break;
        }
        const rows = group === "models" ? parseModelFiles(outcome.result) : parseAtlasFiles(outcome.result);
        const onDisk = group === "atlas" ? parseAgeRanges(outcome.result) : null;
        if (onDisk !== null) {
          tell({ type: "status", onDisk });
        }
        if (rows !== null) {
          set({ [group]: rows });
        }
        if (!fetchSucceeded(outcome.result)) {
          failed = true;
          break;
        }
      }
    } catch {
      failed = true;
    } finally {
      set({ activity: null, fetchQueued: false, fetchFailed: failed, run: null, stopping: false });
    }
    await loadAtlas();
    await loadSystem();
    ended();
  }

  /** Send the fetches asked for, one after the other: the files of the banner before the atlases of the rows. */
  async function run(): Promise<void> {
    fetching = true;
    try {
      while (state().server === "ready") {
        const range = state().fetchQueued ? null : nextDownload(store.getState().atlases);
        if (!state().fetchQueued && range === null) {
          return;
        }
        if (range === null) {
          await fetchMissing();
        } else {
          await download(range);
        }
      }
    } finally {
      // In the turn the last look was taken in, so that nothing asked for since is passed over.
      fetching = false;
    }
  }

  function pump(): void {
    if (!fetching) {
      // What a listener of the store throws ends this run and not the ones after it.
      void run().catch(() => undefined);
    }
  }

  function environmentTold(outcome: InvokeOutcome): void {
    const told = outcome.ok ? parseEnvironment(outcome.result) : null;
    if (told !== null) {
      set({ environment: told, ...(told.state === "building" ? {} : { build: null, stopping: state().activity !== null && state().stopping }) });
    }
  }

  async function buildEnvironment(): Promise<void> {
    environmentTold(
      await runJob(BUILD_ENVIRONMENT, undefined, (progress) => {
        const build = parseBuild(progress);
        if (state().environment?.state === "building" && build !== null) {
          const at = now();
          const moved = build.stage !== state().build?.stage;
          set({ build, heard: at, now: at, ...(moved ? { since: at } : {}) });
        }
      }),
    );
    if (state().environment?.state !== "ready") {
      set({ run: null });
      ended();
    } else if (state().server === "ready" && state().models !== null && state().atlas !== null) {
      carryOn();
      pump();
    }
  }

  function setUp(): void {
    if (state().run !== null || state().activity !== null || state().fetchQueued || state().environment?.state === "building") {
      return;
    }
    const plan = planOf(state());
    const at = now();
    if (plan.includes("environment")) {
      set({ run: plan, environment: { state: "building", problem: null }, build: null, stopping: false, fetchFailed: false, heard: at, since: at, now: at });
      void buildEnvironment();
    } else if (plan.length > 0) {
      set({ run: plan, fetchQueued: true, stopping: false, heard: at, since: at, now: at });
      pump();
    }
  }

  function stop(): void {
    if (state().stopping) {
      return;
    }
    if (state().environment?.state === "building" || state().activity !== null) {
      set({ stopping: true });
      running?.cancel();
    } else if (state().run !== null) {
      set({ run: null, fetchQueued: false });
    }
  }

  // A build that already runs is followed to its end: one asked for while it runs is that one.
  void invoke("shell.environment").then((outcome) => {
    environmentTold(outcome);
    if (state().environment?.state === "building") {
      const at = now();
      set({ heard: at, since: at, now: at });
      void buildEnvironment();
    }
  });
  shell.onServerState((server) => {
    set({ server });
    if (server === "ready") {
      void load().catch(() => undefined);
    } else if ((server === "failed" || server === "stopped") && state().run !== null && state().environment?.state !== "building") {
      set({ run: null, fetchQueued: false });
    }
  });
  return store;
}

/**
 * Keep the frame told of what the setup finds from the call onward: the one-word
 * state of the system, and whether the app lacks something it needs to run.
 * The store is told the time each second, by which what runs is seen to move
 * or to have stalled.
 */
export function followSetup(store: SetupStore, tell: (summary: Mark, needed: boolean | null) => void): void {
  const told = (): void => {
    const view = viewOf(store.getState().setup);
    tell(view.summary, view.needed);
  };
  store.subscribe(told);
  told();
  setInterval(() => {
    store.getState().tick();
  }, TICK_MS);
}
