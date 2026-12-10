import { existsSync } from "node:fs";
import { mkdir, rename, rm } from "node:fs/promises";
import { join } from "node:path";

import { readFile } from "node:fs/promises";

import type { BuildStage, EnvironmentStatus } from "../../api.mjs";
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

/** How far a build is: the stage it is at, what the stage has counted so far, and the share of the whole build done. */
export interface BuildProgress {
  readonly stage: BuildStage;
  /** How much of what the stage counts is done and how much there is: bytes of the download, packages of the install. */
  readonly counted: { readonly done: number; readonly of: number } | null;
  readonly fraction: number;
}

/** A line pip writes as it takes up one more package of those it was given. */
const PACKAGE_TAKEN_UP = /^\s*(Collecting|Processing|Requirement already satisfied:) /;
/** A line pip writes of a package of the list that is not for this machine. */
const PACKAGE_LEFT_OUT = /^\s*Ignoring .* markers /;

/** The packages taken up and those there are to take up, after one more line of what pip writes. */
export function packagesAfter(counted: { readonly done: number; readonly of: number }, line: string): { readonly done: number; readonly of: number } {
  if (PACKAGE_LEFT_OUT.test(line)) {
    return { done: counted.done, of: Math.max(counted.done, counted.of - 1) };
  }
  return PACKAGE_TAKEN_UP.test(line) && counted.done < counted.of ? { done: counted.done + 1, of: counted.of } : counted;
}
const DOWNLOAD_TOLD_MS = 100;
/** The least time between two reports that tell nothing new but that the build is alive. */
const BEAT_MS = 500;
/** The share of the install stage that is over once every package is fetched and only the writing of them is left. */
const FETCHED_SHARE = 0.8;

/** The packages a lock file pins, one line each. */
export function packagesIn(lock: string): number {
  return lock.split("\n").filter((line) => /^[A-Za-z0-9][A-Za-z0-9._-]*(\[[^\]]*\])?==/.test(line)).length;
}

const INSTALL_FAILED = "The packages could not be installed";

/** What is said of a build that failed, from the step it failed in and what was recorded of it. */
export function failureReason(step: Step, reason: string, detail: string): string {
  if (reason === "mismatch") {
    return "The download is not the file that was expected";
  }
  if (reason === "archive") {
    return "The download could not be unpacked";
  }
  switch (step) {
    case "download":
      return "The download did not complete";
    case "unpack":
      return "The download could not be unpacked";
    case "create":
      return "Python could not be set up";
    case "install": {
      const said = detail.split("\n").findLast((line) => line.startsWith("ERROR: "));
      return said === undefined ? INSTALL_FAILED : `${INSTALL_FAILED}: ${said.slice("ERROR: ".length, 200).trim()}`;
    }
    case "verify":
      return "The new environment did not start";
    case "switch":
      return "The new environment could not be put to use";
  }
}

export interface Bootstrap {
  status(): Promise<EnvironmentStatus>;
  /**
   * Build the environment of the manifest, taking up a build that was
   * interrupted where it stopped, and answer with how it stands afterwards.
   * `onProgress` is told the stage as each begins, and again whenever what
   * the stage counts has moved. A build asked for while one runs is that one.
   */
  build(onProgress?: (progress: BuildProgress) => void): Promise<EnvironmentStatus>;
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
    // One line for each part of a download, where the bar of a terminal would write none to a pipe.
    "--progress-bar",
    "raw",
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
      const { step, reason, detail } = state.lastError;
      return { state: "failed", problem: step === "download" ? "download" : "build", reason: failureReason(step, reason, detail) };
    }
    return { state: "needed", problem: null };
  }

  async function command(step: Step, python: string, args: readonly string[], signal: AbortSignal, onLine?: (line: string) => void): Promise<void> {
    const ran = await run(python, args, {
      // Unbuffered, so that each line is heard when it is written and not when a block of them is full.
      env: { ...cleanEnv(options.env), PYTHONUNBUFFERED: "1" },
      signal,
      ...(onLine === undefined ? {} : { onLine }),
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

  async function verify(python: string, signal: AbortSignal, onLine: () => void): Promise<void> {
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
      onLine();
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

  async function carryOut(build: Extract<Plan, { kind: "build" }>, signal: AbortSignal, onProgress: (progress: BuildProgress) => void): Promise<void> {
    /** Tell how far a stage is: `share` of it done, from 0 to 1. */
    let last: { readonly progress: BuildProgress; readonly at: number } | null = null;
    const tell = (stage: Step, share: number, counted: BuildProgress["counted"] = null): void => {
      // A download tells of every piece it receives, thousands in a second: a few of them are enough to see it move.
      if (stage === "download" && last !== null && last.progress.counted !== null && counted !== null && counted.done < counted.of && Date.now() - last.at < DOWNLOAD_TOLD_MS) {
        return;
      }
      const next = STEPS[STEPS.indexOf(stage) + 1];
      const end = next === undefined ? 1 : STARTS[next];
      last = { progress: { stage, counted, fraction: STARTS[stage] + (end - STARTS[stage]) * Math.min(1, Math.max(0, share)) }, at: Date.now() };
      onProgress(last.progress);
    };
    /** Tell again what was told last: a stage that writes while it counts nothing new is alive all the same. */
    const beat = (): void => {
      if (last !== null && Date.now() - last.at >= BEAT_MS) {
        last = { progress: last.progress, at: Date.now() };
        onProgress(last.progress);
      }
    };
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
      tell(name, 0);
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
          tell("download", received / total, { done: received, of: total });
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
      let counted = { done: 0, of: packagesIn(await readFile(lockPath, "utf8")) };
      const count = (): void => {
        tell("install", counted.of === 0 ? 0 : (FETCHED_SHARE * counted.done) / counted.of, counted);
      };
      count();
      const offline = await wheelsComplete(python, lockPath, build.lock, signal);
      await command("install", python, installArgs(lockPath, build.lock, offline ? layout.wheels : null), signal, (line) => {
        const after = packagesAfter(counted, line);
        if (after !== counted) {
          counted = after;
          count();
        } else if (line.startsWith("Installing collected packages")) {
          // The writing of the packages tells nothing of how far it is.
          tell("install", FETCHED_SHARE);
        } else {
          beat();
        }
      });
    });
    await step("verify", false, () => verify(python, signal, beat));
    await step("switch", false, () => writeCurrent(layout, build.version));
    tell("switch", 1);
  }

  async function buildOnce(abort: AbortController, onProgress: (progress: BuildProgress) => void): Promise<void> {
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
