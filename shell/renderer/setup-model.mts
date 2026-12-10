import type { BuildStage, EnvironmentStatus, InvokeOutcome, ServerStatus } from "../api.mjs";
import { isRecord } from "./json.mjs";

export type Tone = "good" | "warn" | "fail" | "run" | "plain";
export type IconName = "check" | "cross" | "alert" | "busy" | "lock" | "plus" | "ring" | "half";

export type FileGroup = "models" | "atlas";

export interface FileRow {
  readonly key: string;
  readonly label: string;
  readonly ready: boolean;
  readonly sizeBytes: number | null;
}

export interface SystemInfo {
  readonly gpu: boolean;
  readonly freeBytes: number | null;
}

/** What is known of the machine: null until it has been asked, "unknown" when asking failed. */
export type SystemKnowledge = SystemInfo | "unknown" | null;

export interface Activity {
  readonly group: FileGroup;
  /** Whether the server reported on the fetch: until then the request may wait behind another job. */
  readonly reported: boolean;
  /** The share of the work done, from 0 to 1; null while it cannot be told. */
  readonly fraction: number | null;
}

/** The parts of a setup, in the order they are done. */
export const PARTS = ["environment", "atlas", "models"] as const;
export type Part = (typeof PARTS)[number];

/** How far a build of the environment is, as its last report told. */
export interface BuildProgress {
  readonly stage: BuildStage;
  /** What the stage counts, done and in all: bytes of its download, packages of its install. */
  readonly counted: { readonly done: number; readonly of: number } | null;
  /** The share of the whole build done, from 0 to 1. */
  readonly fraction: number | null;
}

/** How long what runs may tell nothing before it is taken to have stalled. */
export const STALL_MS = 180_000;

export interface SetupState {
  readonly server: ServerStatus;
  /** How the environment the app builds stands; null until it has been asked. */
  readonly environment: EnvironmentStatus | null;
  /** What the build that runs last reported; null until it has. */
  readonly build: BuildProgress | null;
  /** Whether what runs was asked to stop. */
  readonly stopping: boolean;
  /** The parts the setup that runs set out to do; null while none runs. */
  readonly run: readonly Part[] | null;
  /** The time, in milliseconds, as the screen last knew it. */
  readonly now: number;
  /** When what runs last told anything, and when the stage it is at began. */
  readonly heard: number;
  readonly since: number;
  readonly models: readonly FileRow[] | null;
  readonly atlas: readonly FileRow[] | null;
  readonly system: SystemKnowledge;
  readonly activity: Activity | null;
  /** Whether the files were asked for and their fetch waits for another download to end. */
  readonly fetchQueued: boolean;
  /** Whether the last attempt to fetch the files left some of them missing. */
  readonly fetchFailed: boolean;
}

export const INITIAL_SETUP: SetupState = {
  server: "starting",
  environment: null,
  build: null,
  stopping: false,
  run: null,
  now: 0,
  heard: 0,
  since: 0,
  models: null,
  atlas: null,
  system: null,
  activity: null,
  fetchQueued: false,
  fetchFailed: false,
};

export interface Mark {
  readonly tone: Tone;
  readonly icon: IconName;
  readonly word: string;
}

export interface Tile {
  readonly label: string;
  readonly value: string;
  readonly note: string;
  readonly tone: Tone;
}

export type BannerAction = "setup" | "restart";

export type Banner =
  | {
      readonly kind: "action";
      readonly text: string;
      readonly action: BannerAction;
      readonly label: string;
      /** Whether the action was taken and waits its turn: it is shown and cannot be taken again. */
      readonly waiting: boolean;
    }
  | {
      readonly kind: "progress";
      /** The stage of what runs, in fixed words. */
      readonly text: string;
      /** How far the stage is by what it counts, or how long it has run when it counts nothing. */
      readonly detail: string;
      readonly fraction: number | null;
      /** Whether what runs can be stopped from the banner: "stopping" once that was asked. */
      readonly cancel: "offered" | "stopping" | null;
    }
  /** What runs has told nothing for too long: it can be started again, or stopped. */
  | { readonly kind: "stalled"; readonly text: string }
  | { readonly kind: "note"; readonly text: string };

export interface SetupView {
  readonly banner: Banner | null;
  /** Whether the app lacks something it needs to run; null while that is being found out. */
  readonly needed: boolean | null;
  readonly tiles: readonly Tile[];
  readonly files: readonly FileRow[];
  readonly summary: Mark;
}

const FILE_LABELS: Readonly<Record<string, string>> = {
  sam_vit_b: "Section finder",
  dinov2_vit_s14: "Feature model",
  predictor: "Position estimator",
  chaosdruid: "Cell bodies",
  ankou: "Nuclei",
  annotation_10: "Atlas labels",
  averaged_nissl_10: "Atlas image",
  atlas_10: "Atlas image",
};

const FALLBACK_LABELS: Readonly<Record<FileGroup, string>> = {
  models: "Model",
  atlas: "Atlas file",
};

const PRESENT_STATES = new Set<unknown>(["verified", "unverified"]);

function fileRows(result: unknown, group: FileGroup): FileRow[] | null {
  if (!isRecord(result) || !Array.isArray(result["files"])) {
    return null;
  }
  const rows: FileRow[] = [];
  for (const file of result["files"]) {
    if (!isRecord(file) || typeof file["name"] !== "string") {
      return null;
    }
    const size = file["size"];
    const present = PRESENT_STATES.has(file["state"]);
    rows.push({
      key: `${group}:${file["name"]}`,
      label: FILE_LABELS[file["name"]] ?? FALLBACK_LABELS[group],
      // An atlas volume is of use once it has been decoded as well as downloaded.
      ready: group === "atlas" ? present && file["cache_built"] === true : present,
      sizeBytes: typeof size === "number" && Number.isFinite(size) && size >= 0 ? size : null,
    });
  }
  return rows;
}

/** The rows of a `models.status` or `models.fetch` result; null when it is not one. */
export function parseModelFiles(result: unknown): FileRow[] | null {
  return fileRows(result, "models");
}

/** The rows of an `atlas.status` or `atlas.fetch` result; null when it is not one. */
export function parseAtlasFiles(result: unknown): FileRow[] | null {
  return fileRows(result, "atlas");
}

/** What a `system.status` result says; null when it is not one. */
export function parseSystem(result: unknown): SystemInfo | null {
  if (!isRecord(result) || !isRecord(result["gpu"]) || !isRecord(result["disk"])) {
    return null;
  }
  const free = result["disk"]["free_bytes"];
  return {
    gpu: result["gpu"]["available"] === true,
    freeBytes: typeof free === "number" && Number.isFinite(free) && free >= 0 ? free : null,
  };
}

/**
 * What an answer to `system.status` leaves known. A failed or unreadable
 * answer leaves what was known before, and "unknown" when that was nothing.
 */
export function systemAfter(outcome: InvokeOutcome, before: SystemKnowledge): SystemInfo | "unknown" {
  const told = outcome.ok ? parseSystem(outcome.result) : null;
  if (told !== null) {
    return told;
  }
  return before === null ? "unknown" : before;
}

/** Whether a fetch result says that every file came through. */
export function fetchSucceeded(result: unknown): boolean {
  return isRecord(result) && result["success"] === true;
}

const UNITS = ["KB", "MB", "GB", "TB"] as const;

/** A size in the largest decimal unit that leaves it at 1 or more, as "375 MB" or "1.2 TB". */
export function formatBytes(bytes: number): string {
  let value = bytes / 1000;
  let unit: string = UNITS[0];
  for (const next of UNITS.slice(1)) {
    if (value < 1000) {
      break;
    }
    value /= 1000;
    unit = next;
  }
  const rounded = value >= 10 ? Math.round(value) : Math.round(value * 10) / 10;
  return `${String(rounded)} ${unit}`;
}

export function fractionOf(current: number, total: number): number | null {
  if (!(total > 0) || !(current >= 0)) {
    return null;
  }
  return Math.min(current / total, 1);
}

export function missingIn(rows: readonly FileRow[] | null): FileRow[] {
  return (rows ?? []).filter((row) => !row.ready);
}

/** What `shell.environment` or `shell.buildEnvironment` answered; null when it is not such an answer. */
export function parseEnvironment(result: unknown): EnvironmentStatus | null {
  if (!isRecord(result)) {
    return null;
  }
  const { state, problem } = result;
  if (state !== "ready" && state !== "needed" && state !== "building" && state !== "failed" && state !== "unavailable") {
    return null;
  }
  const { reason } = result;
  return {
    state,
    problem: problem === "download" || problem === "build" ? problem : null,
    ...(typeof reason === "string" && reason !== "" ? { reason } : {}),
  };
}

/** What a report of a build tells; null when it names no stage. */
export function parseBuild(report: { readonly current: number; readonly total: number; readonly message: string }): BuildProgress | null {
  const [stage, done, of] = report.message.split(" ");
  if (!isStage(stage)) {
    return null;
  }
  const counted = done === undefined || of === undefined ? null : { done: Number(done), of: Number(of) };
  return {
    stage,
    counted: counted !== null && Number.isFinite(counted.done) && counted.of > 0 ? counted : null,
    fraction: fractionOf(report.current, report.total),
  };
}

const STAGE_LABELS: Readonly<Record<BuildStage, string>> = {
  download: "Downloading",
  unpack: "Unpacking",
  create: "Preparing",
  install: "Installing packages",
  verify: "Checking",
  switch: "Checking",
};

function isStage(name: string | undefined): name is BuildStage {
  return name !== undefined && Object.hasOwn(STAGE_LABELS, name);
}

/** A length of time as minutes and seconds, "0:07" or "12:40". */
export function formatElapsed(ms: number): string {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  return `${String(Math.floor(seconds / 60))}:${String(seconds % 60).padStart(2, "0")}`;
}

/** The parts that are missing, as far as is known: the files cannot be told of before the environment runs. */
export function missingParts(state: SetupState): Part[] | null {
  const environment = state.environment?.state;
  if (environment === undefined) {
    return null;
  }
  if (environment === "needed" || environment === "failed" || environment === "building") {
    return ["environment"];
  }
  if (state.server !== "ready" || state.models === null || state.atlas === null) {
    return null;
  }
  return PARTS.filter((part) => part !== "environment" && missingIn(state[part]).length > 0);
}

/** The parts a setup asked for now would set out to do; none when nothing can be done yet. */
export function planOf(state: SetupState): Part[] {
  const missing = missingParts(state) ?? [];
  // What the environment will find missing cannot be known before it runs: the whole of it is planned.
  return missing.includes("environment") ? [...PARTS] : missing;
}

function needed(state: SetupState): boolean | null {
  if (isDown(state.server) && state.environment !== null && state.environment.state !== "building") {
    return true;
  }
  const missing = missingParts(state);
  return missing === null ? null : missing.length > 0 || state.run !== null;
}

function isDown(server: ServerStatus): boolean {
  return server === "failed" || server === "stopped";
}

function environmentTile(server: ServerStatus, environment: EnvironmentStatus | null): Tile {
  switch (environment?.state) {
    case "needed":
      return { label: "ENVIRONMENT", value: "NEEDS YOU", note: "", tone: "warn" };
    case "building":
      return { label: "ENVIRONMENT", value: "BUILDING", note: "", tone: "run" };
    case "failed":
      return { label: "ENVIRONMENT", value: "FAILED", note: "", tone: "fail" };
    case "unavailable":
      if (isDown(server)) {
        return { label: "ENVIRONMENT", value: "NOT AVAILABLE", note: "", tone: "fail" };
      }
      break;
    case "ready":
    case undefined:
      break;
  }
  switch (server) {
    case "ready":
      return { label: "ENVIRONMENT", value: "READY", note: "", tone: "good" };
    case "starting":
    case "restarting":
      return { label: "ENVIRONMENT", value: "STARTING", note: "", tone: "run" };
    case "failed":
    case "stopped":
      return { label: "ENVIRONMENT", value: "NOT READY", note: "", tone: "fail" };
  }
}

function gpuTile(system: SystemKnowledge): Tile {
  if (system === null) {
    return { label: "GPU", value: "CHECKING", note: "", tone: "plain" };
  }
  if (system === "unknown") {
    return { label: "GPU", value: "UNKNOWN", note: "", tone: "plain" };
  }
  return system.gpu
    ? { label: "GPU", value: "READY", note: "", tone: "good" }
    : { label: "GPU", value: "NOT FOUND", note: "RUNS WILL BE SLOW", tone: "warn" };
}

function diskTile(system: SystemKnowledge): Tile {
  const free = system === null || system === "unknown" ? null : system.freeBytes;
  return { label: "FREE DISK", value: free === null ? "—" : formatBytes(free), note: "", tone: "plain" };
}

/** The share of the whole setup done, from the share done of the part it is at. */
function overall(state: SetupState, part: Part, share: number | null): number | null {
  const parts = state.run ?? [part];
  const at = parts.indexOf(part);
  return share === null || at < 0 ? share : (at + share) / parts.length;
}

/** What runs, as one line: the stage in fixed words, and how far it is or how long it has run. */
function running(state: SetupState): { readonly text: string; readonly detail: string; readonly fraction: number | null } | null {
  const elapsed = formatElapsed(state.now - state.since);
  if (state.environment?.state === "building") {
    const build = state.build;
    if (build === null) {
      return { text: "Starting", detail: elapsed, fraction: null };
    }
    if (build.counted === null) {
      return { text: STAGE_LABELS[build.stage], detail: elapsed, fraction: null };
    }
    const { done, of } = build.counted;
    return {
      text: STAGE_LABELS[build.stage],
      detail: build.stage === "download" ? `${formatBytes(done)} of ${formatBytes(of)}` : `${String(done)} of ${String(of)}`,
      fraction: overall(state, "environment", build.fraction),
    };
  }
  if (state.activity !== null) {
    const { group, fraction } = state.activity;
    return {
      text: group === "models" ? "Downloading the models" : "Preparing the atlas",
      detail: fraction === null ? elapsed : "",
      fraction: overall(state, group, fraction),
    };
  }
  // A run whose files wait behind another download is told by the action it took, which waits.
  return state.run === null || state.fetchQueued ? null : { text: "Starting", detail: elapsed, fraction: null };
}

function isStalled(state: SetupState): boolean {
  return running(state) !== null && !state.stopping && state.now - state.heard > STALL_MS;
}

function progress(state: SetupState): Banner | null {
  const line = running(state);
  if (line === null) {
    return null;
  }
  return isStalled(state) ? { kind: "stalled", text: "Setup has stalled" } : { kind: "progress", ...line, cancel: state.stopping ? "stopping" : "offered" };
}

const SETUP_NEEDED = "Setup is needed";

function banner(state: SetupState, missing: readonly FileRow[]): Banner | null {
  switch (state.environment?.state) {
    case "building":
      return progress(state);
    case "failed":
      return {
        kind: "action",
        text: state.environment.reason ?? (state.environment.problem === "download" ? "The environment could not be downloaded" : "The environment could not be built"),
        action: "setup",
        label: "Retry",
        waiting: false,
      };
    case "needed":
      return { kind: "action", text: SETUP_NEEDED, action: "setup", label: "Set up", waiting: false };
    case "unavailable":
      if (isDown(state.server)) {
        return { kind: "note", text: "The environment cannot be built on this computer yet" };
      }
      break;
    case "ready":
    case undefined:
      break;
  }
  if (isDown(state.server)) {
    return { kind: "action", text: "The environment did not start", action: "restart", label: "Try again", waiting: false };
  }
  const line = progress(state);
  if (line !== null) {
    return line;
  }
  if (state.server !== "ready" || missing.length === 0) {
    return null;
  }
  if (state.fetchFailed) {
    const [only] = missing;
    const what = missing.length === 1 && only !== undefined ? only.label : `${String(missing.length)} files`;
    return { kind: "action", text: `${what} did not download`, action: "setup", label: "Retry", waiting: state.fetchQueued };
  }
  // Told before it is asked for: what is missing is downloaded only once the action is taken.
  const sizes = missing.map((row) => row.sizeBytes);
  const size = sizes.reduce<number | null>((sum, bytes) => (sum === null || bytes === null ? null : sum + bytes), 0);
  return {
    kind: "action",
    text: size === null || size === 0 ? SETUP_NEEDED : `${SETUP_NEEDED} · ${formatBytes(size)} to download`,
    action: "setup",
    label: "Set up",
    waiting: state.fetchQueued,
  };
}

function summary(state: SetupState, missing: readonly FileRow[]): Mark {
  if (isStalled(state)) {
    return { tone: "warn", icon: "alert", word: "STALLED" };
  }
  if (state.environment?.state === "building") {
    return { tone: "run", icon: "busy", word: "BUILDING" };
  }
  if (state.environment?.state === "needed") {
    return { tone: "warn", icon: "alert", word: "NEEDS YOU" };
  }
  if (state.environment?.state === "failed" || isDown(state.server)) {
    return { tone: "fail", icon: "alert", word: "NOT READY" };
  }
  if (state.server !== "ready" || state.models === null || state.atlas === null) {
    return { tone: "run", icon: "busy", word: "STARTING" };
  }
  if (state.activity !== null) {
    return { tone: "run", icon: "busy", word: state.activity.group === "models" ? "DOWNLOADING" : "PREPARING" };
  }
  if (missing.length > 0) {
    return {
      tone: "fail",
      icon: "alert",
      word: missing.length === 1 ? "1 FILE MISSING" : `${String(missing.length)} FILES MISSING`,
    };
  }
  return { tone: "good", icon: "check", word: "SYSTEM READY" };
}

/** What the Setup screen and the status of the sidebar show for a state. */
export function viewOf(state: SetupState): SetupView {
  const files = [...(state.models ?? []), ...(state.atlas ?? [])];
  const missing = missingIn(files);
  return {
    banner: banner(state, missing),
    needed: needed(state),
    tiles: [environmentTile(state.server, state.environment), gpuTile(state.system), diskTile(state.system)],
    files,
    summary: summary(state, missing),
  };
}
