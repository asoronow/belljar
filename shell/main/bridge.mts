import { basename, isAbsolute, relative, sep } from "node:path";

import {
  BUILD_ENVIRONMENT,
  FOLDER_PURPOSES,
  INVALID_PARAMS,
  JOB_METHODS,
  SERVER_METHODS,
  SHELL_METHODS,
  isRecord,
  type EnvironmentStatus,
  type Failure,
  type FolderPurpose,
  type InvokeOutcome,
  type JobMethod,
  type JobProgress,
  type Params,
  type ProgressFrame,
  type ServerMethod,
  type ShellMethod,
  type UpdateStatus,
} from "../api.mjs";
import { RpcError, RpcTimeoutError, type CallOptions } from "./rpc-client.mjs";
import { isStem, type TileImage, type TileMeta } from "./tiles.mjs";

/** The id the server knows a request by. */
export type RequestId = number;

/** A request of the window as it reached the main process. */
export interface BridgeRequest {
  readonly id: RequestId;
  readonly result: Promise<unknown>;
}

/** What the bridge reaches: the server, the window and the parts of the main process. */
export interface BridgeTargets {
  /** Send a request to the server and answer with its id at once. */
  request(method: ServerMethod, params: Params | undefined, options: CallOptions): BridgeRequest;
  /** Ask the server to stop the job of a request. */
  cancel(id: RequestId): Promise<unknown>;
  /** Send one report of a run to the window. */
  report(frame: ProgressFrame): void;
  /** Stop the server and start it again. */
  restartServer(): void;
  /** Let the user choose a folder, or the one file of a purpose that is a file; null when they chose none. */
  chooseFolder(purpose: FolderPurpose): Promise<string | null>;
  /** Move a file or a folder to the trash of the system; rejects when it cannot be moved. */
  trash(path: string): Promise<void>;
  /** The meta of the tiles of a section of a project, or null while there is none to read. */
  readTileMeta(folder: string, stem: string, image: TileImage): Promise<TileMeta>;
  /**
   * The environment the app builds for its server. Left out when the server
   * is not run from it, where there is nothing to build.
   */
  readonly environment?: EnvironmentTarget;
  /** The updates of the app. Left out where it does not look for them. */
  readonly updates?: UpdatesTarget;
}

/** What the bridge asks of the updater. */
export interface UpdatesTarget {
  /** Whether a newer version is known of. */
  status(): UpdateStatus;
  /** Look for a newer version, then answer as `status` does. */
  check(): Promise<UpdateStatus>;
  /** Restart into the update that is ready, or open where a newer version is downloaded. */
  apply(): void;
}

/** What the bridge asks of the Python environment the app builds. */
export interface EnvironmentTarget {
  /** How the environment stands. */
  status(): Promise<EnvironmentStatus>;
  /** Build it, telling how far the build is, and answer with how it stands once the build has ended. */
  build(onProgress: (progress: JobProgress) => void): Promise<EnvironmentStatus>;
  /** Stop the build that runs. */
  stop(): void;
}

const NOTHING_TO_BUILD: EnvironmentStatus = { state: "ready", problem: null };
const NO_UPDATE: UpdateStatus = { state: "none" };

/** How long one of the quick calls may take to be answered. */
export const CALL_TIME_LIMIT_MS = 120_000;

/**
 * The calls the server answers from what it holds or from a small file, so
 * that one left unanswered means the server hangs. Every other call reads
 * images or an atlas and takes as long as they are large: none has a limit.
 */
export const QUICK_METHODS: readonly ServerMethod[] = ["ping", "config.get", "settings.get", "settings.set", "settings.reset", "projects.recent", "projects.forget", "log.get", "log.follow", "log.unfollow"];

/**
 * The params that name a folder, in every method of the server. A path under
 * any other name is not confined to the folders the window knows.
 */
const FOLDER_PARAMS = ["folder", "project", "images", "detection_images"] as const;

const UNKNOWN_FOLDER = "A folder is not one chosen in this window or listed to it";
const PROJECT_RUNNING = "A run of this project is in progress";
const NOT_LISTED = "The files of the project could not be listed";
const BUILD_TILES: JobMethod = "view.build_tiles";

function isServerMethod(method: unknown): method is ServerMethod {
  return SERVER_METHODS.some((allowed) => allowed === method);
}

function isShellMethod(method: unknown): method is ShellMethod {
  return SHELL_METHODS.some((allowed) => allowed === method);
}

function isJobMethod(method: unknown): method is JobMethod {
  return JOB_METHODS.some((allowed) => allowed === method);
}

function isFolderPurpose(purpose: unknown): purpose is FolderPurpose {
  return FOLDER_PURPOSES.some((allowed) => allowed === purpose);
}

function failure(error: Failure): InvokeOutcome {
  return { ok: false, error };
}

function refused(code: number | null, message: string): InvokeOutcome {
  return failure({ kind: "refused", code, message });
}

function folderOf(value: unknown): string | null {
  return isRecord(value) && typeof value["folder"] === "string" ? value["folder"] : null;
}

/** The folders a request names: under the folder params, and as the sources of an older version. */
function namedFolders(params: Params): readonly unknown[] {
  const sources = params["sources"];
  return [...FOLDER_PARAMS.map((name) => params[name]), ...(isRecord(sources) ? Object.values(sources) : [])].filter(
    (value) => value !== undefined && value !== null,
  );
}

/** The names of the sections a request gives: one, a list of them or of what is said of each, or an object keyed by them. */
function namedSections(params: Params): readonly unknown[] {
  const { sections } = params;
  const listed = Array.isArray(sections)
    ? sections.map((entry: unknown) => (isRecord(entry) ? entry["section"] : entry))
    : isRecord(sections)
      ? Object.keys(sections)
      : [];
  return [...[params["section"], params["stem"]].filter((value) => value !== undefined && value !== null), ...listed];
}

/** A run of the server: its request once it is sent, the project it works in, and its end. */
interface ServerRun {
  request: RequestId | null;
  readonly method: JobMethod;
  /** The folder of the project the run reads and writes; null for a run of no project. */
  readonly folder: string | null;
  readonly ended: Promise<void>;
}

/** What stops a run: the request of the server it is, or the build of the environment. */
type Running = ServerRun | { readonly build: true };

/** The folder of the project a run works in: a step names it `project`, every other run `folder`. */
function projectOf(params: Params): string | null {
  const folder = params["project"] ?? params["folder"];
  return typeof folder === "string" ? folder : null;
}

/** What `project.own_entries` answered with: the paths to trash, and the names of the folders it leaves. */
interface OwnEntries {
  readonly entries: readonly string[];
  readonly kept: readonly string[];
}

/**
 * The entries `project.own_entries` answered with, when each is the folder of
 * the project or lies in it; null for any other answer.
 */
function ownEntries(result: unknown, folder: string): OwnEntries | null {
  const entries: unknown = isRecord(result) ? result["entries"] : null;
  const left: unknown = isRecord(result) ? result["kept"] : null;
  if (!Array.isArray(entries) || entries.length === 0 || !Array.isArray(left)) {
    return null;
  }
  const kept = left.filter((path) => typeof path === "string").map((path) => basename(path));
  const own: string[] = [];
  for (const entry of entries) {
    if (typeof entry !== "string" || !isAbsolute(entry)) {
      return null;
    }
    const within = relative(folder, entry);
    if (within === ".." || within.startsWith(`..${sep}`) || isAbsolute(within)) {
      return null;
    }
    own.push(entry);
  }
  return { entries: own, kept };
}

/** What carries out the requests of the window, as `createBridge` makes it. */
export interface Bridge {
  /** Carry out a call of the window and answer it. */
  (method: unknown, params: unknown): Promise<InvokeOutcome>;
  /** Start a run under the token the window gave it; every report of it is sent stamped with that token. */
  run(token: unknown, method: unknown, params: unknown): Promise<InvokeOutcome>;
  /** Ask for the run of a token to be stopped; a token of no run is passed over. */
  cancel(token: unknown): Promise<void>;
  /** Whether a folder is one the user chose in this window, or one of a project the server listed to it. */
  knowsFolder(folder: string): boolean;
}

/**
 * Make what carries out the requests of the window. Only the methods of the
 * allowlist reach the server, and what comes back of a failure is its code
 * and message: the traceback the server attaches stays on this side. Of what
 * a method takes, the folders and the names of sections are checked here,
 * since paths are made of them; the rest is checked by the server.
 *
 * @remarks The bridge keeps the folders the user chose in a dialog and the
 * folders of the projects the server listed or answered with. Every folder a
 * request names must be one of them: the window cannot point the server at a
 * path of its own making. The same folders are the ones whose tiles the
 * window is served.
 */
export function createBridge(targets: BridgeTargets): Bridge {
  const running = new Map<string, Running>();
  const known = new Set<string>();

  function learn(method: ServerMethod, result: unknown): void {
    if (method === "projects.recent" && isRecord(result) && Array.isArray(result["projects"])) {
      for (const folder of result["projects"].map(folderOf)) {
        if (folder !== null) {
          known.add(folder);
        }
      }
    }
    // The server answers with the folder as it keeps it, which can be spelled otherwise
    // than the one the user chose.
    const answered = method === "project.create" || method === "project.import_legacy" || method === "project.open";
    const folder = answered ? folderOf(result) : null;
    if (folder !== null) {
      known.add(folder);
    }
  }

  function strangeFolder(params: Params): boolean {
    return namedFolders(params).some((folder) => typeof folder !== "string" || !known.has(folder));
  }

  async function askServer(
    method: ServerMethod,
    params: Params | undefined,
    onProgress?: (progress: JobProgress) => void,
    sent: (id: RequestId) => void = () => undefined,
  ): Promise<InvokeOutcome> {
    const options = onProgress !== undefined ? { onProgress } : QUICK_METHODS.includes(method) ? { timeoutMs: CALL_TIME_LIMIT_MS } : {};
    const request = targets.request(method, params, options);
    sent(request.id);
    try {
      const result = await request.result;
      learn(method, result);
      return { ok: true, result };
    } catch (error) {
      if (error instanceof RpcError) {
        return failure({ kind: "failed", code: error.code, message: error.message });
      }
      if (error instanceof RpcTimeoutError) {
        return failure({ kind: "unavailable", code: null, message: "The server did not answer in time" });
      }
      return failure({ kind: "unavailable", code: null, message: "The server is not running" });
    }
  }

  /** Why the folders and sections of a request keep it from the server; null when they do not. */
  async function foldersProblem(method: ServerMethod, params: Params): Promise<string | null> {
    // The server makes the names of files of the name of a section.
    if (!namedSections(params).every(isStem)) {
      return "A section is named without a path";
    }
    // Outside a project a step takes folders under names of its own.
    if (method.startsWith("pipeline.") && typeof params["project"] !== "string") {
      return "project names the project the step is run in";
    }
    if (strangeFolder(params)) {
      // A window opened straight at a project names its folder before any is listed.
      await askServer("projects.recent", undefined);
    }
    return strangeFolder(params) ? UNKNOWN_FOLDER : null;
  }

  async function deleteProject(folder: string): Promise<InvokeOutcome> {
    const runs = [...running.values()].filter((run): run is ServerRun => "folder" in run && run.folder === folder);
    if (runs.some((run) => run.method !== BUILD_TILES || run.request === null)) {
      return refused(null, PROJECT_RUNNING);
    }
    // Tiles are built without being asked for, and a build left to run would write into what is removed.
    for (const run of runs) {
      await cancelRun(run);
      await run.ended;
    }
    const listed = await askServer("project.own_entries", { folder });
    if (!listed.ok) {
      return listed;
    }
    const own = ownEntries(listed.result, folder);
    if (own === null) {
      return refused(null, NOT_LISTED);
    }
    const { entries, kept } = own;
    const failed: string[] = [];
    for (const [index, entry] of entries.entries()) {
      // The last entry is what makes the folder a project: it stays while anything else does.
      if (index === entries.length - 1 && failed.length > 0) {
        break;
      }
      try {
        await targets.trash(entry);
      } catch {
        failed.push(basename(entry));
      }
    }
    if (failed.length > 0) {
      return { ok: true, result: { deleted: false, failed, kept } };
    }
    // A list that cannot be written keeps the project, marked as missing, with its own way off the list.
    await askServer("projects.forget", { folder });
    return { ok: true, result: { deleted: true, failed, kept } };
  }

  async function answerShell(method: ShellMethod, params: Params): Promise<InvokeOutcome> {
    switch (method) {
      case "shell.deleteProject": {
        const { folder } = params;
        if (typeof folder !== "string" || !known.has(folder)) {
          return refused(INVALID_PARAMS, UNKNOWN_FOLDER);
        }
        return deleteProject(folder);
      }
      case "shell.restartServer":
        targets.restartServer();
        return { ok: true, result: null };
      case "shell.environment":
        return { ok: true, result: (await targets.environment?.status()) ?? NOTHING_TO_BUILD };
      case "shell.update":
        return { ok: true, result: (params["check"] === true ? await targets.updates?.check() : targets.updates?.status()) ?? NO_UPDATE };
      case "shell.applyUpdate":
        if (running.size > 0) {
          return refused(null, "A job is running");
        }
        targets.updates?.apply();
        return { ok: true, result: null };
      case "shell.chooseFolder": {
        const purpose = params["purpose"];
        if (!isFolderPurpose(purpose)) {
          return refused(INVALID_PARAMS, `purpose must be one of ${FOLDER_PURPOSES.join(", ")}`);
        }
        const answer = await targets.chooseFolder(purpose);
        // A dialog answers with absolute paths; anything else is not passed on as a folder.
        if (answer === null || !isAbsolute(answer)) {
          return { ok: true, result: null };
        }
        if (purpose !== "model") {
          known.add(answer);
        }
        return { ok: true, result: answer };
      }
      case "shell.tileMeta": {
        const { folder, stem } = params;
        if (typeof folder !== "string" || !isStem(stem)) {
          return refused(INVALID_PARAMS, "folder and stem name the section");
        }
        if (!known.has(folder)) {
          return refused(INVALID_PARAMS, UNKNOWN_FOLDER);
        }
        return { ok: true, result: await targets.readTileMeta(folder, stem, params["detection"] === true ? "detection" : "alignment") };
      }
    }
  }

  const invoke = async (method: unknown, params: unknown): Promise<InvokeOutcome> => {
    if (params !== undefined && !isRecord(params)) {
      return refused(INVALID_PARAMS, "params must be an object of named values");
    }
    if (isShellMethod(method)) {
      return answerShell(method, params ?? {});
    }
    if (!isServerMethod(method) || isJobMethod(method)) {
      return refused(-32601, "This method is not one the window may call");
    }
    const problem = await foldersProblem(method, params ?? {});
    return problem === null ? askServer(method, params) : refused(INVALID_PARAMS, problem);
  };

  async function run(token: unknown, method: unknown, params: unknown): Promise<InvokeOutcome> {
    if (typeof token !== "string" || token === "" || running.has(token)) {
      return refused(INVALID_PARAMS, "A run is started under a token of its own");
    }
    if (params !== undefined && !isRecord(params)) {
      return refused(INVALID_PARAMS, "params must be an object of named values");
    }
    const report = (progress: JobProgress): void => {
      targets.report({ ...progress, token });
    };
    if (method === BUILD_ENVIRONMENT) {
      running.set(token, { build: true });
      try {
        return { ok: true, result: (await targets.environment?.build(report)) ?? NOTHING_TO_BUILD };
      } finally {
        running.delete(token);
      }
    }
    if (!isJobMethod(method)) {
      return refused(-32601, "This method is not one the window may run");
    }
    let end: () => void = () => undefined;
    const started: ServerRun = {
      request: null,
      method,
      folder: projectOf(params ?? {}),
      ended: new Promise<void>((resolve) => {
        end = resolve;
      }),
    };
    running.set(token, started);
    try {
      const problem = await foldersProblem(method, params ?? {});
      if (problem !== null) {
        return refused(INVALID_PARAMS, problem);
      }
      return await askServer(method, params, report, (request) => {
        started.request = request;
      });
    } finally {
      running.delete(token);
      end();
    }
  }

  async function cancelRun(run: ServerRun): Promise<void> {
    if (run.request !== null) {
      // The job answers its own request once it has stopped; whether the server took the
      // cancelling is told there, so a cancel that fails is no failure of its own.
      await targets.cancel(run.request).catch(() => undefined);
    }
  }

  async function cancel(token: unknown): Promise<void> {
    const run = typeof token === "string" ? running.get(token) : undefined;
    if (run === undefined) {
      return;
    }
    if ("build" in run) {
      targets.environment?.stop();
    } else {
      await cancelRun(run);
    }
  }

  return Object.assign(invoke, { run, cancel, knowsFolder: (folder: string) => known.has(folder) });
}
