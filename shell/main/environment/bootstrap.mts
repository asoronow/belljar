import { existsSync } from "node:fs";
import { mkdir, rename, rm } from "node:fs/promises";
import { join } from "node:path";

import type { EnvironmentStatus } from "../../api.mjs";
import { RpcClient } from "../rpc-client.mjs";
import { BuildError, download, sha256Of } from "./download.mjs";
import {
  NO_STATE,
  STEPS,
  builtPython,
  layoutOf,
  readCurrent,
  readState,
  unpackedPython,
  versionDir,
  writeCurrent,
  writeState,
  type BuildState,
  type Layout,
  type Step,
} from "./layout.mjs";
import { archiveUrl, planOf, type Lock, type Manifest, type Plan } from "./manifest.mjs";
import { run } from "./run.mjs";
import { unpack, type UnpackLimits } from "./untar.mjs";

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
  readonly env: NodeJS.ProcessEnv;
  /** Whether the machine has an NVIDIA GPU to install the wheels of. */
  hasNvidia(): Promise<boolean>;
  readonly unpackLimits?: UnpackLimits;
  /** How long the server of a new environment has to answer its first ping. */
  readonly verifyTimeoutMs?: number;
  readonly installTimeoutMs?: number;
}

export interface Bootstrap {
  status(): Promise<EnvironmentStatus>;
  /**
   * Build the environment of the manifest, taking up a build that was
   * interrupted where it stopped, and answer with how it stands afterwards.
   * `onProgress` is told the share of the work done, or null while it cannot
   * be told. A build asked for while one runs is that one.
   */
  build(onProgress?: (fraction: number | null) => void): Promise<EnvironmentStatus>;
  /** Stop the build that runs. What it finished is kept for the next one. */
  stop(): void;
  /** Remove the folders of the versions built here, and the record of them. */
  reset(): Promise<void>;
}

/** Where each step starts in the share of the work a build reports. */
const STARTS: Readonly<Record<Step, number>> = { download: 0, unpack: 0.25, create: 0.35, install: 0.4, verify: 0.9, switch: 0.99 };

/** The variables of the user's shell that would lead an interpreter or pip elsewhere are left out. */
function cleanEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  return Object.fromEntries(Object.entries(env).filter(([name]) => !/^(PYTHON|PIP_|VIRTUAL_ENV$|CONDA_)/i.test(name)));
}

function installArgs(lockPath: string, lock: Lock, wheels: string | null): string[] {
  return [
    "-m",
    "pip",
    "--isolated",
    "install",
    "--no-input",
    "--disable-pip-version-check",
    "--require-hashes",
    "--only-binary",
    ":all:",
    ...(wheels === null ? (lock.index === null ? [] : ["--extra-index-url", lock.index]) : ["--no-index", "--find-links", wheels]),
    "-r",
    lockPath,
  ];
}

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
      return { state: "failed", problem: state.lastError.step === "download" ? "download" : "build" };
    }
    return { state: "needed", problem: null };
  }

  async function command(step: Step, python: string, args: readonly string[], signal: AbortSignal): Promise<void> {
    const ran = await run(python, args, {
      env: cleanEnv(options.env),
      signal,
      ...(options.installTimeoutMs === undefined ? {} : { timeoutMs: options.installTimeoutMs }),
    });
    signal.throwIfAborted();
    if (ran.status !== 0) {
      throw new BuildError("command", `${step}: exit status ${String(ran.status)}\n${ran.tail}`);
    }
  }

  /** Whether everything the lock names can be installed from the folder of wheels, as pip itself tells. */
  async function wheelsComplete(python: string, lockPath: string, lock: Lock, signal: AbortSignal): Promise<boolean> {
    if (!existsSync(layout.wheels)) {
      return false;
    }
    const tried = await run(python, [...installArgs(lockPath, lock, layout.wheels), "--dry-run"], { env: cleanEnv(options.env), signal });
    signal.throwIfAborted();
    return tried.status === 0;
  }

  async function verify(python: string, signal: AbortSignal): Promise<void> {
    const inherited = cleanEnv(options.env);
    const client = new RpcClient({
      command: python,
      args: ["-m", "belljar.server"],
      env: { ...inherited, PYTHONPATH: join(options.appRoot, "python", "src"), PYTHONUTF8: "1", PYTHONUNBUFFERED: "1" },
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
        throw new BuildError("verify", log.slice(-20).join("\n"));
      }
    } finally {
      signal.removeEventListener("abort", stop);
      await client.stop();
    }
  }

  async function carryOut(build: Extract<Plan, { kind: "build" }>, signal: AbortSignal, onProgress: (fraction: number | null) => void): Promise<void> {
    const folder = versionDir(layout, build.version);
    const before = await readState(layout);
    let state: BuildState = {
      version: build.version,
      steps: before.version === build.version ? before.steps : [],
      lastError: null,
      // Recorded before the folder is made, so that a reset knows of it whatever happens next.
      created: before.created.includes(build.version) ? before.created : [...before.created, build.version],
    };
    await writeState(layout, state);
    await mkdir(folder, { recursive: true });

    const doneBefore: readonly Step[] = state.steps;
    let redo = false;
    const step = async (name: Step, kept: boolean, work: () => Promise<void>): Promise<void> => {
      signal.throwIfAborted();
      onProgress(STARTS[name]);
      if (redo || !doneBefore.includes(name) || !kept) {
        redo = true;
        state = { ...state, steps: STEPS.slice(0, STEPS.indexOf(name)) };
        await writeState(layout, state);
        try {
          await work();
        } catch (error) {
          if (!signal.aborted) {
            const reason = error instanceof BuildError ? error.reason : "command";
            const detail = error instanceof Error ? error.message : String(error);
            await writeState(layout, { ...state, lastError: { step: name, reason, detail: detail.slice(-4000) } });
          }
          throw error;
        }
      }
      state = { ...state, steps: STEPS.slice(0, STEPS.indexOf(name) + 1) };
      await writeState(layout, state);
    };

    const archive = join(layout.downloads, build.interpreter.file);
    const base = unpackedPython(folder, platform);
    const python = builtPython(folder, platform);
    const lockPath = join(options.locksDir, build.lock.file);

    const whole = existsSync(archive) && (await sha256Of(archive, signal)) === build.interpreter.sha256;
    await step("download", whole, () =>
      download({
        url: archiveUrl(options.baseUrl, build.interpreter.file),
        dest: archive,
        size: build.interpreter.size,
        sha256: build.interpreter.sha256,
        signal,
        onProgress: (received, total) => {
          onProgress(STARTS.download + (STARTS.unpack - STARTS.download) * (received / total));
        },
      }),
    );
    await step("unpack", existsSync(base), async () => {
      const unpacking = join(folder, "unpacking");
      await rm(unpacking, { recursive: true, force: true });
      await rm(join(folder, "python"), { recursive: true, force: true });
      await unpack(archive, unpacking, options.unpackLimits, signal);
      if (!existsSync(unpackedPython(unpacking, platform))) {
        await rm(unpacking, { recursive: true, force: true });
        throw new BuildError("archive", "The archive holds no interpreter");
      }
      await rename(join(unpacking, "python"), join(folder, "python"));
      await rm(unpacking, { recursive: true, force: true });
    });
    await step("create", existsSync(python), async () => {
      await rm(join(folder, "env"), { recursive: true, force: true });
      await command("create", base, ["-I", "-m", "venv", join(folder, "env")], signal);
    });
    await step("install", true, async () => {
      if ((await sha256Of(lockPath, signal)) !== build.lock.sha256) {
        throw new BuildError("mismatch", "The list of packages is not the one of the manifest");
      }
      onProgress(null);
      const offline = await wheelsComplete(python, lockPath, build.lock, signal);
      await command("install", python, installArgs(lockPath, build.lock, offline ? layout.wheels : null), signal);
    });
    await step("verify", false, () => verify(python, signal));
    await step("switch", false, () => writeCurrent(layout, build.version));
    onProgress(1);
  }

  async function buildOnce(abort: AbortController, onProgress: (fraction: number | null) => void): Promise<void> {
    const planned = await plan();
    if (planned.kind !== "build" || (await isCurrent())) {
      return;
    }
    try {
      await carryOut(planned, abort.signal, onProgress);
    } catch (error) {
      if (!abort.signal.aborted && !(error instanceof BuildError)) {
        // Recorded by the step it happened in, or before any step: either way the status tells.
        const state = await readState(layout);
        if (state.lastError === null) {
          await writeState(layout, { ...state, version: planned.version, lastError: { step: "download", reason: "command", detail: String(error) } });
        }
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
    async reset() {
      running?.abort.abort();
      await running?.done;
      const state = await readState(layout);
      for (const version of state.created) {
        await rm(versionDir(layout, version), { recursive: true, force: true });
      }
      await rm(layout.current, { force: true });
      await writeState(layout, NO_STATE);
    },
  };
}
