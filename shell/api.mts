/** How the Python server stands, as the main process tells the window. */
export type ServerStatus = "stopped" | "starting" | "ready" | "restarting" | "failed";

/**
 * A state of the server with its place in the order the states are entered,
 * so that one read on request cannot pass for newer than one pushed since.
 */
export interface StampedStatus {
  readonly sequence: number;
  readonly status: ServerStatus;
}

/** The channels between the window and the main process. */
export const CHANNELS = {
  invoke: "belljar:invoke",
  run: "belljar:run",
  cancel: "belljar:cancel",
  progress: "belljar:progress",
  serverState: "belljar:server-state",
  log: "belljar:log",
  consoleStart: "belljar:console-start",
  consoleWrite: "belljar:console-write",
  consoleResize: "belljar:console-resize",
  consoleRestart: "belljar:console-restart",
  consoleData: "belljar:console-data",
  consoleExit: "belljar:console-exit",
} as const;

/**
 * One report of a run: how far it is, what it is at, and the section it works on.
 */
export interface JobProgress {
  readonly current: number;
  readonly total: number;
  /** The stage of the work, as the run words it. */
  readonly message: string;
  readonly section: string | null;
  /** True of the one report a job sends when the server takes it up; until then it waits its turn. */
  readonly started: boolean;
}

/** A report as it crosses to the window: stamped with the token of the run it belongs to. */
export interface ProgressFrame extends JobProgress {
  readonly token: string;
}

/** The steps of the pipeline, each run in the project of a folder. */
export const STEP_METHODS = [
  "pipeline.max_projection",
  "pipeline.sharpen",
  "pipeline.estimate",
  "pipeline.align",
  "pipeline.detect",
  "pipeline.count",
] as const;

/** The methods of the server the window may reach: the allowlist of the bridge. */
export const SERVER_METHODS = [
  "ping",
  "config.get",
  "models.status",
  "atlas.status",
  "system.status",
  "models.fetch",
  "atlas.fetch",
  "projects.recent",
  "projects.forget",
  "project.open",
  "project.status",
  "project.preview",
  "project.preview_edit",
  "project.set_settings",
  "project.set_detection_images",
  "project.rename",
  "project.own_entries",
  "project.create",
  "project.import_legacy",
  "view.build_tiles",
  "view.tiles_status",
  "view.atlas_slice",
  "view.region_at",
  "review.positions.get",
  "review.positions.set",
  "review.positions.repredict",
  "review.mask.get",
  "review.mask.set",
  "settings.get",
  "settings.set",
  "settings.reset",
  ...STEP_METHODS,
  "review.alignment.get",
  "review.alignment.set",
  "view.label_outlines",
  "view.label_at",
  "review.labels.get",
  "review.labels.set",
  "view.regions",
  "review.detections.get",
  "log.get",
  "log.follow",
  "log.unfollow",
] as const;

/** The methods of the server that run as jobs, which the window may cancel once it has started them. */
export const JOB_METHODS = [
  "models.fetch",
  "atlas.fetch",
  "project.create",
  "project.import_legacy",
  "view.build_tiles",
  ...STEP_METHODS,
] as const;

/** The folders of an older version `project.import_legacy` takes beside the images. */
export const LEGACY_SOURCES = ["max", "sharpened", "alignment", "detections", "counts"] as const;
/** One of {@link LEGACY_SOURCES}. */
export type LegacySource = (typeof LEGACY_SOURCES)[number];

/**
 * What the main process answers itself. `shell.chooseFolder` takes `{purpose}`
 * and answers with the absolute path of the folder the user chose, or of the
 * file where the purpose is one, or null;
 * `shell.tileMeta` takes `{folder, stem, detection}` and answers with how the
 * tiles of that section stand; `shell.update` looks for a newer version first
 * when `{check: true}` is given; `shell.applyUpdate` restarts into an update
 * that is ready, or opens where a newer version is downloaded, and is refused
 * while a job runs; `shell.deleteProject` takes `{folder}` and answers as
 * {@link DeletedProject} tells.
 */
export const SHELL_METHODS = [
  "shell.restartServer",
  "shell.chooseFolder",
  "shell.tileMeta",
  "shell.environment",
  "shell.update",
  "shell.applyUpdate",
  "shell.deleteProject",
] as const;

/**
 * What `shell.deleteProject` answers. The project's own files, as
 * `project.own_entries` lists them, are moved to the trash of the system and
 * the project is taken off the recent ones; the images it was made of are
 * left where they are.
 *
 * @remarks It is refused while a run of the project is under way.
 */
export interface DeletedProject {
  /** True once everything of the project is in the trash. */
  readonly deleted: boolean;
  /** The names of the entries that could not be moved to the trash; the project stays listed while there are any. */
  readonly failed: readonly string[];
  /** The names of the folders left in place because they hold files that are not the project's. */
  readonly kept: readonly string[];
}

/** The build of the environment the server runs from: a run of the main process itself. */
export const BUILD_ENVIRONMENT = "shell.buildEnvironment";

/** Everything the window starts as a run with progress and cancel. */
export const RUN_METHODS = [...JOB_METHODS, BUILD_ENVIRONMENT] as const;

/**
 * How the environment the app builds for its server stands: ready to run
 * from, needed and not built, being built, failed at the last build, or
 * unavailable when none can be built on this machine.
 */
export const ENVIRONMENT_STATES = ["ready", "needed", "building", "failed", "unavailable"] as const;
/** One of {@link ENVIRONMENT_STATES}. */
export type EnvironmentState = (typeof ENVIRONMENT_STATES)[number];

/**
 * What `shell.environment` answers, and a run of `shell.buildEnvironment`
 * once the build has ended.
 */
export interface EnvironmentStatus {
  readonly state: EnvironmentState;
  /** Of a failed build, whether the download failed or the building. */
  readonly problem: "download" | "build" | null;
  /** Of a failed build, a sentence that says what failed; absent when there is none to give. */
  readonly reason?: string;
}

/**
 * The stages of a build of the environment, in their order. A build names
 * the stage it is at in the message of each report of its progress.
 */
export const BUILD_STAGES = ["create", "install", "verify"] as const;
/** One of {@link BUILD_STAGES}. */
export type BuildStage = (typeof BUILD_STAGES)[number];

/**
 * Whether there is a newer version of the app: none that is known of, one
 * downloaded and ready to restart into, or one available to download by hand.
 */
export const UPDATE_STATES = ["none", "ready", "available"] as const;
/** What `shell.update` answers. */
export interface UpdateStatus {
  readonly state: (typeof UPDATE_STATES)[number];
}

/** What the user is asked to choose in a dialog of the system: a folder, or for `model` one file. */
export const FOLDER_PURPOSES = ["images", "project", "legacy", "model"] as const;
/** One of {@link FOLDER_PURPOSES}. */
export type FolderPurpose = (typeof FOLDER_PURPOSES)[number];

/** A method of the server the window may reach. */
export type ServerMethod = (typeof SERVER_METHODS)[number];
/** A method of the server that reports progress and can be cancelled. */
export type JobMethod = (typeof JOB_METHODS)[number];
/** A step of the pipeline. */
export type StepMethod = (typeof STEP_METHODS)[number];
/** A method the main process answers by itself. */
export type ShellMethod = (typeof SHELL_METHODS)[number];
/** A method that is started as a run and followed through its handle. */
export type RunMethod = (typeof RUN_METHODS)[number];
/** What the window asks and is answered at once. */
export type CallMethod = Exclude<ServerMethod, JobMethod> | ShellMethod;

/** The named values a request carries. */
export type Params = Readonly<Record<string, unknown>>;

/** Why a request came to nothing. */
export type FailureKind = "refused" | "unavailable" | "failed";

/** A request that came to nothing, as the window is told of it. */
export interface Failure {
  readonly kind: FailureKind;
  readonly code: number | null;
  readonly message: string;
}

/**
 * The JSON-RPC code of params that do not fit the method: what the server and the main
 * process refuse a request with, in a sentence written for the user.
 */
export const INVALID_PARAMS = -32602;

/** The JSON-RPC code a request is answered with when it is cancelled or a newer one takes its place. */
export const REQUEST_CANCELLED = -32800;

/** How a request ended: its result, or the failure. */
export type InvokeOutcome =
  | { readonly ok: true; readonly result: unknown }
  | { readonly ok: false; readonly error: Failure };

/** Stops what a subscription passes on. */
export type Unsubscribe = () => void;

/**
 * One run the window started: its progress, its end, and the way to stop it.
 *
 * @remarks Only the reports of this run reach its listeners.
 */
export interface JobHandle {
  /** The token that tells this run from every other. */
  readonly id: string;
  /** Settled once, when the run ends; a cancelled run ends as the server answers it. */
  readonly done: Promise<InvokeOutcome>;
  /** Hear each report of the run. */
  onProgress(listener: (progress: JobProgress) => void): Unsubscribe;
  /** Ask for the run to be stopped. Its end is still told by `done`. */
  cancel(): void;
}

/** What the window is given of the main process. */
export interface ShellApi {
  /** Ask a call and wait for its answer. */
  invoke(method: CallMethod, params?: Params): Promise<InvokeOutcome>;
  /** Start a run and answer with its handle at once. */
  run(method: RunMethod, params?: Params): JobHandle;
  /** The listener is first called with the state at the time of subscribing. */
  onServerState(listener: (status: ServerStatus) => void): Unsubscribe;
  /**
   * The listener is called with the lines the server logs while it is
   * followed (`log.follow`), a burst at a time, each time as `log.get` answers.
   */
  onLog(listener: (answer: unknown) => void): Unsubscribe;
}

/** The size of a terminal, in characters. */
export interface ConsoleSize {
  readonly cols: number;
  readonly rows: number;
}

/**
 * How the shell of the console stands once it is asked for: running, not
 * started because the app's Python environment is not there, or failed to
 * start.
 */
export const CONSOLE_STATES = ["running", "unavailable", "failed"] as const;
/** One of {@link CONSOLE_STATES}. */
export type ConsoleState = (typeof CONSOLE_STATES)[number];

/**
 * The one shell of the console, which the main process runs in a
 * pseudoterminal and keeps while the app runs.
 *
 * @remarks What is typed is all the window sends of a command: the shell,
 * its folder and its environment are the main process's to choose.
 */
export interface ConsoleApi {
  /** Start the shell at this size, or answer how the one that runs stands. */
  start(size: ConsoleSize): Promise<ConsoleState>;
  /** Send what the user typed. */
  write(data: string): void;
  /** Tell the shell the size the terminal has. */
  resize(size: ConsoleSize): void;
  /** End the shell and start another. */
  restart(size: ConsoleSize): Promise<ConsoleState>;
  /** What the shell writes, as it writes it. */
  onData(listener: (data: string) => void): Unsubscribe;
  /** Told once for each shell that ended by itself. */
  onExit(listener: () => void): Unsubscribe;
}

/** Everything the preload gives the window: the server's side and the console. */
export interface WindowApi extends ShellApi {
  readonly console: ConsoleApi;
}

/** Whether a value is an object with named members, and not an array or null. */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
