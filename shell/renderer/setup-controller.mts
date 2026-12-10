import type { InvokeOutcome, Method, Params, ShellApi } from "../api.mjs";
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
  type RowsContext,
} from "./atlases-model.mjs";
import { isSuperseded } from "./section-model.mjs";
import {
  INITIAL_SETUP,
  fetchSucceeded,
  fractionOf,
  missingIn,
  parseAtlasFiles,
  parseEnvironment,
  parseModelFiles,
  systemAfter,
  type FileGroup,
  type SetupState,
} from "./setup-model.mjs";

const FETCH_METHODS = { models: "models.fetch", atlas: "atlas.fetch" } as const;
const FETCH_ORDER: readonly FileGroup[] = ["models", "atlas"];
const BUILD_METHOD = "shell.buildEnvironment";

export interface SetupHooks {
  /** Called each time what the screen shows may have changed. */
  onChange(): void;
  /** Called each time the server becomes ready, with the other questions asked of it then. */
  onReady?(): Promise<void>;
}

export interface SetupController {
  state(): SetupState;
  atlases(): AtlasesState;
  /** The rows of the atlases as they stand. */
  rows(): AtlasRow[];
  /** Ask for the files the banner of the screen says are missing. */
  fetchFiles(): void;
  atlasAction(range: AgeRange, action: RowAction): void;
  restartServer(): void;
  /** Build the environment, or take up the build that failed or was stopped. */
  buildEnvironment(): void;
  stopBuild(): void;
}

/**
 * What the Setup screen asks of the server, and what it knows from the
 * answers. The server runs one job at a time, and a progress report names
 * its method and not its request. So one fetch is sent at a time from here:
 * the files the banner asks for first, then the atlases asked for in their
 * rows, in the order they were asked for.
 */
export function createSetupController(shell: ShellApi, hooks: SetupHooks): SetupController {
  let state: SetupState = INITIAL_SETUP;
  let atlases: AtlasesState = INITIAL_ATLASES;
  let fetching = false;

  function set(change: Partial<SetupState>): void {
    state = { ...state, ...change };
    hooks.onChange();
  }

  function tell(event: AtlasEvent): void {
    atlases = atlasesAfter(atlases, event);
    hooks.onChange();
  }

  /** A request that could not even be made is answered as one the server was not there for. */
  async function invoke(method: Method, params?: Params): Promise<InvokeOutcome> {
    try {
      return await shell.invoke(method, params);
    } catch {
      return { ok: false, error: { kind: "unavailable", code: null, message: "The request could not be made" } };
    }
  }

  async function loadSystem(): Promise<void> {
    const outcome = await invoke("system.status");
    set({ system: systemAfter(outcome, state.system) });
  }

  async function loadAtlas(): Promise<void> {
    const atlas = await invoke("atlas.status");
    if (!atlas.ok) {
      return;
    }
    const onDisk = parseAgeRanges(atlas.result);
    if (onDisk !== null) {
      atlases = atlasesAfter(atlases, { type: "status", onDisk });
    }
    set({ atlas: parseAtlasFiles(atlas.result) ?? state.atlas });
  }

  async function load(): Promise<void> {
    const [models] = await Promise.all([invoke("models.status"), loadAtlas(), hooks.onReady?.()]);
    set({ models: models.ok ? parseModelFiles(models.result) : state.models });
    // Asked last: the first answer takes the server a few seconds, during which it reads nothing else.
    await loadSystem();
    pump();
  }

  async function download(range: AgeRange): Promise<void> {
    tell({ type: "started", range });
    let end: DownloadEnd = "failed";
    try {
      const outcome = await invoke("atlas.fetch", { age_range: range });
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
        if (missingIn(state[group]).length === 0) {
          continue;
        }
        set({ activity: { group, reported: false, fraction: null }, fetchQueued: false, fetchFailed: false });
        const outcome = await invoke(FETCH_METHODS[group]);
        if (!outcome.ok) {
          failed = true;
          continue;
        }
        const rows = group === "models" ? parseModelFiles(outcome.result) : parseAtlasFiles(outcome.result);
        const onDisk = group === "atlas" ? parseAgeRanges(outcome.result) : null;
        if (onDisk !== null) {
          atlases = atlasesAfter(atlases, { type: "status", onDisk });
        }
        if (rows !== null) {
          set({ [group]: rows });
        }
        failed ||= !fetchSucceeded(outcome.result);
      }
    } catch {
      failed = true;
    } finally {
      set({ activity: null, fetchQueued: false, fetchFailed: failed });
    }
    await loadAtlas();
    await loadSystem();
  }

  /** Send the fetches asked for, one after the other: the files of the banner before the atlases of the rows. */
  async function run(): Promise<void> {
    fetching = true;
    try {
      while (state.server === "ready") {
        const range = state.fetchQueued ? null : nextDownload(atlases);
        if (!state.fetchQueued && range === null) {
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
      // What a listener of the screen throws ends this run and not the ones after it.
      void run().catch(() => undefined);
    }
  }

  function context(): RowsContext {
    const activity = state.activity;
    const adult =
      activity?.group === "atlas" && activity.reported ? "downloading" : activity !== null || state.fetchQueued ? "waiting" : "idle";
    return { serverReady: state.server === "ready", adult };
  }

  async function askEnvironment(method: "shell.environment" | "shell.buildEnvironment"): Promise<void> {
    const outcome = await invoke(method);
    const told = outcome.ok ? parseEnvironment(outcome.result) : null;
    if (told !== null) {
      set({ environment: told, buildStopping: false, ...(told.state === "building" ? {} : { buildFraction: null }) });
    }
  }

  void askEnvironment("shell.environment");
  shell.onServerState((server) => {
    set({ server });
    if (server === "ready") {
      void load().catch(() => undefined);
    }
  });
  shell.onProgress((progress) => {
    const activity = state.activity;
    if (progress.method === BUILD_METHOD) {
      if (state.environment?.state === "building") {
        set({ buildFraction: fractionOf(progress.current, progress.total) });
      }
    } else if (activity !== null && progress.method === FETCH_METHODS[activity.group]) {
      set({ activity: { group: activity.group, reported: true, fraction: fractionOf(progress.current, progress.total) } });
    } else if (activity === null && atlases.running !== null && progress.method === FETCH_METHODS.atlas) {
      tell({ type: "progress", fraction: fractionOf(progress.current, progress.total) });
    }
  });

  return {
    state: () => state,
    atlases: () => atlases,
    rows: () => atlasRows(atlases, context()),
    fetchFiles() {
      if (state.activity === null && !state.fetchQueued) {
        set({ fetchQueued: true });
        pump();
      }
    },
    atlasAction(range, action) {
      if (action !== "cancel") {
        tell({ type: "ask", range });
        pump();
      } else if (atlases.running?.range === range) {
        void invoke("shell.cancel", { method: "atlas.fetch" });
      } else {
        tell({ type: "withdraw", range });
      }
    },
    restartServer() {
      void invoke("shell.restartServer");
    },
    buildEnvironment() {
      if (state.environment?.state !== "building") {
        set({ environment: { state: "building", problem: null }, buildFraction: null, buildStopping: false });
        void askEnvironment(BUILD_METHOD);
      }
    },
    stopBuild() {
      if (state.environment?.state === "building" && !state.buildStopping) {
        set({ buildStopping: true });
        void invoke("shell.stopEnvironment");
      }
    },
  };
}
