import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import type { BuildStage, EnvironmentStatus } from "../../api.mjs";
import { RpcClient } from "../rpc-client.mjs";
import { serverEnv } from "../server-command.mjs";
import { builtPython, layoutOf, readCurrent, readState, versionDir, writeCurrent, writeState, type Layout } from "./layout.mjs";
import { archiveUrl, interpreterListing, planOf, type Lock, type Manifest, type Plan } from "./manifest.mjs";
import { run } from "./run.mjs";

/** What a {@link Bootstrap} is made over. */
export interface BootstrapOptions {
  readonly homeDir: string;
  readonly platform: string;
  readonly arch: string;
  /** The directory that holds `python/src`, where the `belljar` package is. */
  readonly appRoot: string;
  readonly manifest: Manifest;
  /** The folder the lock files of the manifest are in. */
  readonly locksDir: string;
  /** The address the interpreter archives are under. */
  readonly baseUrl: string;
  /** The folder the interpreter archive that ships with the app is in. */
  readonly bundledDir: string;
  readonly env: NodeJS.ProcessEnv;
  /** The `uv` command that fetches the interpreter and installs the packages. */
  readonly uv: string;
  /** Whether the machine has an NVIDIA GPU to install the wheels of. */
  hasNvidia(): Promise<boolean>;
  /** How long the server of a new environment has to answer its first ping. */
  readonly verifyTimeoutMs?: number;
}

/**
 * The pinned `uv` the environment is built with: the resource a packaged app
 * carries, or in a checkout the one `scripts/vendor-uv.mjs` fetches.
 */
export function uvPath(where: { readonly resourcesPath: string | null; readonly appRoot: string; readonly platform: string; readonly arch: string }): string {
  const binary = where.platform === "win32" ? "uv.exe" : "uv";
  return where.resourcesPath === null ? join(where.appRoot, "vendor", "uv", `${where.platform}-${where.arch}`, binary) : join(where.resourcesPath, binary);
}

/**
 * The folder the interpreter archive ships in: the resources of a packaged
 * app, or in a checkout where `scripts/vendor-python.mjs` puts it.
 */
export function bundledDir(where: { readonly resourcesPath: string | null; readonly appRoot: string; readonly platform: string; readonly arch: string }): string {
  return where.resourcesPath ?? join(where.appRoot, "vendor", "python", `${where.platform}-${where.arch}`);
}

/**
 * Where `uv` is told the interpreter is: the archive that ships with the app,
 * or with none there its address under `baseUrl`. `uv` checks either against
 * the hash of the manifest.
 */
export function interpreterSource(file: string, from: { readonly bundledDir: string; readonly baseUrl: string }): string {
  const bundled = join(from.bundledDir, file);
  return existsSync(bundled) ? pathToFileURL(bundled).href : archiveUrl(from.baseUrl, file);
}

/** How far a build is: the stage it is at, and the share of the whole build done. */
export interface BuildProgress {
  readonly stage: BuildStage;
  readonly fraction: number;
}

/** The builder of the Python environment the server runs from. */
export interface Bootstrap {
  /** How the environment of the manifest stands on this machine. */
  status(): Promise<EnvironmentStatus>;
  /**
   * Build the environment of the manifest and answer with how it stands
   * afterwards. `onProgress` is told the stage as each begins, and again
   * while the stage is alive. A build asked for while one runs is that one.
   */
  build(onProgress?: (progress: BuildProgress) => void): Promise<EnvironmentStatus>;
  /** Stop the build that runs. What it has fetched is kept for the next one. */
  stop(): void;
}

/** The time between two reports of a stage that tells nothing itself: `uv` writes no progress to a pipe. */
const BEAT_MS = 500;
/** Where each stage starts in the share of the work a build reports. */
const STARTS: Readonly<Record<BuildStage, number>> = { create: 0, install: 0.2, verify: 0.9 };
const INSTALL_FAILED = "The packages could not be installed";

class StageError extends Error {
  readonly stage: BuildStage;

  constructor(stage: BuildStage, detail: string) {
    super(detail);
    this.stage = stage;
  }
}

/** The sentence that says why a build failed, from the stage it failed in and what `uv` wrote. */
export function failureReason(stage: BuildStage, detail: string): string {
  switch (stage) {
    case "create":
      return "Python could not be set up";
    case "install": {
      const said = detail.split("\n").find((line) => line.startsWith("error: "));
      return said === undefined ? INSTALL_FAILED : `${INSTALL_FAILED}: ${said.slice("error: ".length, 200).trim()}`;
    }
    case "verify":
      return "The new environment did not start";
  }
}

/** The variables of the user's shell that would lead an interpreter or `uv` elsewhere are left out. */
function cleanEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  return Object.fromEntries(Object.entries(env).filter(([name]) => !/^(PYTHON|PIP_|UV_|VIRTUAL_ENV$|CONDA_)/i.test(name)));
}

function syncArgs(python: string, lockPath: string, lock: Lock): string[] {
  return [
    "pip",
    "sync",
    "--python",
    python,
    "--require-hashes",
    "--only-binary",
    ":all:",
    // The lock of a second index is resolved across both; `uv` would otherwise take a package from the first index that has it.
    ...(lock.index === null ? [] : ["--extra-index-url", lock.index, "--index-strategy", "unsafe-best-match"]),
    lockPath,
  ];
}

/** Make the builder of the environment; nothing is built until `build` is called. */
export function createBootstrap(options: BootstrapOptions): Bootstrap {
  const { platform, manifest } = options;
  const layout: Layout = layoutOf(options.homeDir);
  let running: { readonly done: Promise<EnvironmentStatus>; readonly abort: AbortController } | null = null;

  async function plan(): Promise<Plan> {
    const first = planOf(manifest, platform, options.arch, false);
    return first.kind === "build" ? planOf(manifest, platform, options.arch, await options.hasNvidia()) : first;
  }

  async function isCurrent(): Promise<boolean> {
    return (await readCurrent(layout)) === manifest.version && existsSync(builtPython(versionDir(layout, manifest.version), platform));
  }

  async function status(): Promise<EnvironmentStatus> {
    if (running !== null) {
      return { state: "building", problem: null };
    }
    if (await isCurrent()) {
      return { state: "ready", problem: null };
    }
    if (planOf(manifest, platform, options.arch, false).kind === "unavailable") {
      return { state: "unavailable", problem: null };
    }
    const state = await readState(layout);
    if (state.version === manifest.version && state.lastError !== null) {
      const { stage, detail } = state.lastError;
      // The first stage fetches the interpreter and does little else.
      return { state: "failed", problem: stage === "create" ? "download" : "build", reason: failureReason(stage, detail) };
    }
    return { state: "needed", problem: null };
  }

  async function verify(python: string, signal: AbortSignal): Promise<void> {
    const client = new RpcClient({
      command: python,
      args: ["-m", "belljar.server"],
      env: serverEnv(cleanEnv(options.env), options.appRoot),
      maxRestarts: 0,
      startTimeoutMs: options.verifyTimeoutMs ?? 120_000,
    });
    const log: string[] = [];
    client.on("log", (line) => {
      log.push(line);
    });
    const stop = (): void => {
      client.killNow();
    };
    signal.addEventListener("abort", stop, { once: true });
    try {
      const answered = await new Promise<boolean>((resolve) => {
        client.on("status", (now) => {
          if (now === "ready") {
            resolve(true);
          } else if (now === "failed" || now === "stopped") {
            resolve(false);
          }
        });
        client.start();
      });
      signal.throwIfAborted();
      if (!answered) {
        throw new Error(log.slice(-20).join("\n"));
      }
    } finally {
      signal.removeEventListener("abort", stop);
      await client.stop();
    }
  }

  async function carryOut(build: Extract<Plan, { kind: "build" }>, signal: AbortSignal, onProgress: (progress: BuildProgress) => void): Promise<void> {
    const folder = versionDir(layout, build.version);
    const python = builtPython(folder, platform);
    const lockPath = join(options.locksDir, build.lock.file);
    const listing = join(folder, "python-downloads.json");
    const interpreter = interpreterListing(build.interpreter, interpreterSource(build.interpreter.file, options));
    const env: NodeJS.ProcessEnv = {
      ...cleanEnv(options.env),
      // On the volume of the environment, so that packages are linked into it and not copied.
      UV_CACHE_DIR: layout.cache,
      UV_PYTHON_INSTALL_DIR: join(folder, "python"),
      UV_PYTHON_DOWNLOADS_JSON_URL: pathToFileURL(listing).href,
      UV_MANAGED_PYTHON: "1",
      UV_NO_CONFIG: "1",
      UV_NO_PROGRESS: "1",
    };

    const stage = async (name: BuildStage, work: () => Promise<void>): Promise<void> => {
      signal.throwIfAborted();
      const progress = { stage: name, fraction: STARTS[name] };
      onProgress(progress);
      const beating = setInterval(() => {
        onProgress(progress);
      }, BEAT_MS);
      try {
        await work();
      } catch (error) {
        throw signal.aborted ? error : new StageError(name, error instanceof Error ? error.message : String(error));
      } finally {
        clearInterval(beating);
      }
    };
    const uv = async (args: readonly string[]): Promise<void> => {
      const ran = await run(options.uv, args, { env, signal });
      signal.throwIfAborted();
      if (ran.status !== 0) {
        throw new Error(`exit status ${String(ran.status)}\n${ran.tail}`);
      }
    };

    await writeState(layout, { version: build.version, lastError: null });
    await mkdir(folder, { recursive: true });
    await stage("create", async () => {
      await writeFile(listing, JSON.stringify(interpreter.listing));
      await uv(["venv", join(folder, "env"), "--python", interpreter.version, "--no-project", "--clear"]);
    });
    await stage("install", async () => {
      if (createHash("sha256").update(await readFile(lockPath)).digest("hex") !== build.lock.sha256) {
        throw new Error("error: the list of packages is not the one of the manifest");
      }
      await uv(syncArgs(python, lockPath, build.lock));
    });
    await stage("verify", () => verify(python, signal));
    await writeCurrent(layout, build.version);
    onProgress({ stage: "verify", fraction: 1 });
  }

  async function buildOnce(abort: AbortController, onProgress: (progress: BuildProgress) => void): Promise<void> {
    const planned = await plan();
    if (planned.kind !== "build" || (await isCurrent())) {
      return;
    }
    try {
      await carryOut(planned, abort.signal, onProgress);
    } catch (error) {
      if (!abort.signal.aborted) {
        const stage = error instanceof StageError ? error.stage : "create";
        const detail = error instanceof Error ? error.message : String(error);
        await writeState(layout, { version: planned.version, lastError: { stage, detail: detail.slice(-4000) } });
      }
    }
  }

  return {
    status,
    build(onProgress = () => undefined) {
      if (running === null) {
        const abort = new AbortController();
        const done = buildOnce(abort, onProgress)
          .catch(() => undefined)
          .then(() => {
            running = null;
            return status();
          });
        running = { done, abort };
      }
      return running.done;
    },
    stop() {
      running?.abort.abort();
    },
  };
}
