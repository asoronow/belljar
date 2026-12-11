export type ServerStatus = "stopped" | "starting" | "ready" | "restarting" | "failed";

/**
 * A state of the server with its place in the order the states were entered,
 * so that one read on request cannot pass for newer than one pushed since.
 */
export interface StampedStatus {
  readonly sequence: number;
  readonly status: ServerStatus;
}

/** The channels between the window and the main process; the preload spells them out again. */
export const CHANNELS = {
  invoke: "belljar:invoke",
  progress: "belljar:progress",
  serverState: "belljar:server-state",
} as const;

export type RequestId = string | number;

export interface Progress {
  readonly id: RequestId;
  readonly method: string;
  readonly current: number;
  readonly total: number;
  readonly message: string;
  readonly section: string | null;
  readonly etaSeconds: number | null;
  /** True of the one report a job sends when the server takes it up; until then it waits its turn. */
  readonly started: boolean;
}

/** The steps of the pipeline, each run in the project of a folder. */
export const STEP_METHODS = [
  "pipeline.max_projection",
  "pipeline.sharpen",
  "pipeline.estimate",
  "pipeline.align",
  "pipeline.detect",
  "pipeline.count",
  "pipeline.collate",
] as const;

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
  "project.create",
  "project.import_legacy",
  "view.build_tiles",
  "view.tiles_status",
  "view.atlas_slice",
  "view.region_at",
  "review.positions.get",
  "review.positions.set",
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
] as const;

/** The methods of the server that run as jobs, which the window may cancel once it started them. */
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
export type LegacySource = (typeof LEGACY_SOURCES)[number];

/**
 * What the main process does itself. `shell.chooseFolder` takes `{purpose}` and
 * answers with the absolute path of the folder the user chose, or null;
 * `shell.cancel` takes `{method}` and stops the jobs of that method this
 * window started, answering with how many it asked to stop; `shell.tileMeta`
 * takes `{folder, stem}` and answers `{tiles: "ready", meta}` with the meta of the
 * tiles of that section, holding only what a viewer reads of one, `{tiles: "none"}`
 * while there is none, or `{tiles: "unreadable"}` when the one there cannot be drawn from.
 * `shell.update` answers with an `UpdateStatus`, after looking for a newer version
 * when `{check: true}` is given; `shell.applyUpdate` restarts into an update that is
 * ready, or opens where a newer version is downloaded, and is refused while a job runs.
 */
export const SHELL_METHODS = [
  "shell.restartServer",
  "shell.chooseFolder",
  "shell.cancel",
  "shell.tileMeta",
  "shell.environment",
  "shell.buildEnvironment",
  "shell.stopEnvironment",
  "shell.update",
  "shell.applyUpdate",
] as const;

/**
 * How the environment the app builds for its server stands: ready to run
 * from, needed and not built, being built, failed at the last build, or
 * unavailable when none can be built on this machine yet.
 */
export const ENVIRONMENT_STATES = ["ready", "needed", "building", "failed", "unavailable"] as const;
export type EnvironmentState = (typeof ENVIRONMENT_STATES)[number];

/**
 * What `shell.environment` answers, and `shell.buildEnvironment` once the
 * build has ended; `shell.stopEnvironment` stops a build. A build reports its
 * progress under the method `shell.buildEnvironment`.
 */
export interface EnvironmentStatus {
  readonly state: EnvironmentState;
  /** Of a failed build, whether it was the download that failed or the building. */
  readonly problem: "download" | "build" | null;
  /** Of a failed build, a sentence that says what failed; absent when there is none to give. */
  readonly reason?: string;
}

/**
 * The stages of a build of the environment, in their order. A build names
 * the stage it is at in the message of each report of its progress, followed
 * where the stage counts something by how much of it is done and how much
 * there is: `download 1048576 21924000` in bytes, `install 37 92` in packages.
 */
export const BUILD_STAGES = ["download", "unpack", "create", "install", "verify", "switch"] as const;
export type BuildStage = (typeof BUILD_STAGES)[number];

/**
 * Whether there is a newer version of the app: none that is known of, one
 * downloaded and ready to restart into, or one available to download by hand.
 */
export const UPDATE_STATES = ["none", "ready", "available"] as const;
export interface UpdateStatus {
  readonly state: (typeof UPDATE_STATES)[number];
}

export const BUILD_ENVIRONMENT = "shell.buildEnvironment";

export const FOLDER_PURPOSES = ["images", "project", "legacy"] as const;
export type FolderPurpose = (typeof FOLDER_PURPOSES)[number];

export type ServerMethod = (typeof SERVER_METHODS)[number];
export type JobMethod = (typeof JOB_METHODS)[number];
export type StepMethod = (typeof STEP_METHODS)[number];
export type ShellMethod = (typeof SHELL_METHODS)[number];
export type Method = ServerMethod | ShellMethod;

export type Params = Readonly<Record<string, unknown>>;

/**
 * Why a request came to nothing. "unknown-folder" is a refusal of its own:
 * the folder named is not one the window was shown or chose, which a window
 * opened straight at a project can tell the user in its own words.
 */
export type FailureKind = "refused" | "unknown-folder" | "unavailable" | "failed";

export interface Failure {
  readonly kind: FailureKind;
  readonly code: number | null;
  readonly message: string;
}

export type InvokeOutcome =
  | { readonly ok: true; readonly result: unknown }
  | { readonly ok: false; readonly error: Failure };

export type Unsubscribe = () => void;

export interface ShellApi {
  invoke(method: Method, params?: Params): Promise<InvokeOutcome>;
  onProgress(listener: (progress: Progress) => void): Unsubscribe;
  /** The listener is first called with the state at the time of subscribing. */
  onServerState(listener: (status: ServerStatus) => void): Unsubscribe;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
