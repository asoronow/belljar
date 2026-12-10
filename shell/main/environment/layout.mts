import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { isRecord } from "../../api.mjs";
import { isVersion } from "./manifest.mjs";

/**
 * Where the environments the app builds are kept, under `.belljar` in the
 * home of the user:
 *
 *     environment/state.json      how the build of a version stands
 *     environment/current.json    the version the server is run from
 *     environment/downloads/      the interpreter archives
 *     environment/wheels/         wheels to install from without a network, when someone put them there
 *     environment/<version>/python   the interpreter as unpacked
 *     environment/<version>/env      the environment the packages are installed in
 */
export interface Layout {
  readonly root: string;
  readonly state: string;
  readonly current: string;
  readonly downloads: string;
  readonly wheels: string;
}

export function layoutOf(homeDir: string): Layout {
  const root = join(homeDir, ".belljar", "environment");
  return {
    root,
    state: join(root, "state.json"),
    current: join(root, "current.json"),
    downloads: join(root, "downloads"),
    wheels: join(root, "wheels"),
  };
}

export function versionDir(layout: Layout, version: string): string {
  if (!isVersion(version)) {
    throw new Error("Not the name of a version");
  }
  return join(layout.root, version);
}

/** The interpreter of an unpacked archive. */
export function unpackedPython(folder: string, platform: string): string {
  return platform === "win32" ? join(folder, "python", "python.exe") : join(folder, "python", "bin", "python3");
}

/** The interpreter of the environment built in the folder of a version. */
export function builtPython(folder: string, platform: string): string {
  return platform === "win32" ? join(folder, "env", "Scripts", "python.exe") : join(folder, "env", "bin", "python3");
}

export const STEPS = ["download", "unpack", "create", "install", "verify", "switch"] as const;
export type Step = (typeof STEPS)[number];

export type FailureReason = "download" | "mismatch" | "archive" | "command" | "verify";

export interface BuildState {
  /** The version the steps are of; null before any build. */
  readonly version: string | null;
  /** The steps of that version that are done, in the order they are run. */
  readonly steps: readonly Step[];
  readonly lastError: { readonly step: Step; readonly reason: FailureReason; readonly detail: string } | null;
  /** The versions whose folders were made here: the only ones a reset removes. */
  readonly created: readonly string[];
}

export const NO_STATE: BuildState = { version: null, steps: [], lastError: null, created: [] };

const REASONS: readonly FailureReason[] = ["download", "mismatch", "archive", "command", "verify"];

function isStep(value: unknown): value is Step {
  return STEPS.some((step) => step === value);
}

function parseState(raw: unknown): BuildState {
  if (!isRecord(raw) || raw["schema"] !== 1) {
    return NO_STATE;
  }
  const version = isVersion(raw["version"]) ? raw["version"] : null;
  const steps = Array.isArray(raw["steps"]) ? raw["steps"].filter(isStep) : [];
  const created = Array.isArray(raw["created"]) ? raw["created"].filter(isVersion) : [];
  const error = raw["last_error"];
  const reason = isRecord(error) ? REASONS.find((known) => known === error["reason"]) : undefined;
  const lastError =
    isRecord(error) && isStep(error["step"]) && reason !== undefined
      ? { step: error["step"], reason, detail: typeof error["detail"] === "string" ? error["detail"] : "" }
      : null;
  // Steps are done in order: one recorded after a step that is not done is not counted.
  const firstMissing = STEPS.findIndex((step) => !steps.includes(step));
  const done = firstMissing === -1 ? [...STEPS] : STEPS.slice(0, firstMissing);
  return { version, steps: version === null ? [] : done, lastError: version === null ? null : lastError, created };
}

export async function readState(layout: Layout): Promise<BuildState> {
  try {
    return parseState(JSON.parse(await readFile(layout.state, "utf8")));
  } catch {
    return NO_STATE;
  }
}

/** Put a file in place whole: a reader finds the old content or the new, never a part. */
async function replaceFile(path: string, text: string): Promise<void> {
  const beside = `${path}.${String(process.pid)}.tmp`;
  await writeFile(beside, text, "utf8");
  await rename(beside, path);
}

export async function writeState(layout: Layout, state: BuildState): Promise<void> {
  await mkdir(layout.root, { recursive: true });
  const written = {
    schema: 1,
    version: state.version,
    steps: state.steps,
    last_error: state.lastError,
    created: state.created,
  };
  await replaceFile(layout.state, `${JSON.stringify(written, null, 2)}\n`);
}

export async function writeCurrent(layout: Layout, version: string): Promise<void> {
  await mkdir(layout.root, { recursive: true });
  await replaceFile(layout.current, `${JSON.stringify({ schema: 1, version }, null, 2)}\n`);
}

function currentOf(text: string): string | null {
  try {
    const raw: unknown = JSON.parse(text);
    return isRecord(raw) && raw["schema"] === 1 && isVersion(raw["version"]) ? raw["version"] : null;
  } catch {
    return null;
  }
}

export async function readCurrent(layout: Layout): Promise<string | null> {
  try {
    return currentOf(await readFile(layout.current, "utf8"));
  } catch {
    return null;
  }
}

/**
 * The interpreter of the environment the server is to be run from, or null
 * when none was built or the one built is no longer there. Read at the
 * moment a server is started, which cannot wait.
 */
export function currentPython(homeDir: string, platform: string): string | null {
  const layout = layoutOf(homeDir);
  let version: string | null;
  try {
    version = currentOf(readFileSync(layout.current, "utf8"));
  } catch {
    return null;
  }
  if (version === null) {
    return null;
  }
  const python = builtPython(versionDir(layout, version), platform);
  return existsSync(python) ? python : null;
}
