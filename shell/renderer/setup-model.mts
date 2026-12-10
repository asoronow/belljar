import type { EnvironmentStatus, InvokeOutcome, ServerStatus } from "../api.mjs";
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

export interface SetupState {
  readonly server: ServerStatus;
  /** How the environment the app builds stands; null until it has been asked. */
  readonly environment: EnvironmentStatus | null;
  /** The share of a build done, from 0 to 1; null while it cannot be told. */
  readonly buildFraction: number | null;
  /** Whether the build that runs was asked to stop. */
  readonly buildStopping: boolean;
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
  buildFraction: null,
  buildStopping: false,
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

export type BannerAction = "fetch" | "restart" | "build";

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
      readonly text: string;
      readonly fraction: number | null;
      /** Whether what runs can be stopped from the banner: "stopping" once that was asked. */
      readonly cancel: "offered" | "stopping" | null;
    }
  | { readonly kind: "note"; readonly text: string };

export interface SetupView {
  readonly banner: Banner | null;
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
  return { state, problem: problem === "download" || problem === "build" ? problem : null };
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

function banner(state: SetupState, missing: readonly FileRow[]): Banner | null {
  switch (state.environment?.state) {
    case "building":
      return {
        kind: "progress",
        text: "Building the environment",
        fraction: state.buildFraction,
        cancel: state.buildStopping ? "stopping" : "offered",
      };
    case "failed":
      return {
        kind: "action",
        text: state.environment.problem === "download" ? "The environment could not be downloaded" : "The environment could not be built",
        action: "build",
        label: "Try again",
        waiting: false,
      };
    case "needed":
      return { kind: "action", text: "The environment needs to be built", action: "build", label: "Build environment", waiting: false };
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
  if (state.activity !== null) {
    return {
      kind: "progress",
      text: state.activity.group === "models" ? "Downloading the models" : "Preparing the atlas",
      fraction: state.activity.fraction,
      cancel: null,
    };
  }
  if (state.server !== "ready" || missing.length === 0) {
    return null;
  }
  const [only] = missing;
  const what = missing.length === 1 && only !== undefined ? only.label : `${String(missing.length)} files`;
  const happened = state.fetchFailed ? "did not download" : missing.length === 1 ? "is missing" : "are missing";
  // "Try again" is for what has been tried: before the first fetch the action is a download.
  return {
    kind: "action",
    text: `${what} ${happened}`,
    action: "fetch",
    label: state.fetchFailed ? "Try again" : "Download",
    waiting: state.fetchQueued,
  };
}

function summary(state: SetupState, missing: readonly FileRow[]): Mark {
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
    tiles: [environmentTile(state.server, state.environment), gpuTile(state.system), diskTile(state.system)],
    files,
    summary: summary(state, missing),
  };
}
