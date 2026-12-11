import { existsSync, readFileSync } from "node:fs";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";

import { BUILD_STAGES, isRecord, type BuildStage } from "../../api.mjs";
import { isVersion } from "./manifest.mjs";

/**
 * Where the environments the app builds are kept, under `.belljar` in the
 * home of the user:
 *
 *     environment/state.json      the version built last, and what its build failed with
 *     environment/current.json    the version the server is run from
 *     environment/cache/          what `uv` fetched
 *     environment/<version>/python   the interpreter
 *     environment/<version>/env      the environment the packages are installed in
 */
export interface Layout {
  readonly root: string;
  readonly state: string;
  readonly current: string;
  readonly cache: string;
}

/** The layout under the home of a user. */
export function layoutOf(homeDir: string): Layout {
  const root = join(homeDir, ".belljar", "environment");
  return {
    root,
    state: join(root, "state.json"),
    current: join(root, "current.json"),
    cache: join(root, "cache"),
  };
}

/**
 * The folder the environment of a version is built in.
 *
 * @throws When the version is not named as one is, since a path is made of it.
 */
export function versionDir(layout: Layout, version: string): string {
  if (!isVersion(version)) {
    throw new Error("Not the name of a version");
  }
  return join(layout.root, version);
}

/** The interpreter of the environment built in the folder of a version. */
export function builtPython(folder: string, platform: string): string {
  return platform === "win32" ? join(folder, "env", "Scripts", "python.exe") : join(folder, "env", "bin", "python3");
}

/** What `state.json` records of the last build. */
export interface BuildState {
  /** The version built last; null before any build. */
  readonly version: string | null;
  /** The stage its build failed in and what the build wrote of the failure; null when it did not fail. */
  readonly lastError: { readonly stage: BuildStage; readonly detail: string } | null;
}

/** The state before any build, and of a record that cannot be read. */
export const NO_STATE: BuildState = { version: null, lastError: null };

function parseState(raw: unknown): BuildState {
  if (!isRecord(raw) || raw["schema"] !== 1 || !isVersion(raw["version"])) {
    return NO_STATE;
  }
  const error = raw["last_error"];
  const stage = isRecord(error) ? BUILD_STAGES.find((known) => known === error["stage"]) : undefined;
  return {
    version: raw["version"],
    lastError: isRecord(error) && stage !== undefined ? { stage, detail: typeof error["detail"] === "string" ? error["detail"] : "" } : null,
  };
}

/** The recorded state of the last build, or {@link NO_STATE} when none can be read. */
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

/** Record the state of a build. */
export async function writeState(layout: Layout, state: BuildState): Promise<void> {
  await mkdir(layout.root, { recursive: true });
  const written = { schema: 1, version: state.version, last_error: state.lastError };
  await replaceFile(layout.state, `${JSON.stringify(written, null, 2)}\n`);
}

/** Record the version the server is run from. */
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

/** The version the server is run from, or null when none is recorded. */
export async function readCurrent(layout: Layout): Promise<string | null> {
  try {
    return currentOf(await readFile(layout.current, "utf8"));
  } catch {
    return null;
  }
}

/**
 * The interpreter of the environment the server is to be run from, or null
 * when none is built or the one built is missing. Read synchronously,
 * since starting a server cannot wait.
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
