import { spawnSync } from "node:child_process";
import { delimiter, join } from "node:path";

import { isRecord } from "../api.mjs";
import { serverCommand, serverEnv, type ServerCommand } from "../main/server-command.mjs";

/** The checkout: the folder that holds `python/` and `shell/`. */
export const APP_ROOT = join(import.meta.dirname, "..", "..");

const SCRIPT = join(APP_ROOT, "python", "scripts", "fixture_project.py");

/** How far the work of a fixture project has come; each stage holds what the ones before it hold. */
export type FixtureStage = "images" | "created" | "estimated" | "aligned";

/** What a fixture project is made with. */
export interface FixtureOptions {
  readonly stage: FixtureStage;
  /** Number of sections, named `s1`, `s2` and so on; 3 when left out. */
  readonly sections?: number;
  /** Planes of each image; more than one makes every image a stack. 1 when left out. */
  readonly planes?: number;
  readonly width?: number;
  readonly height?: number;
}

/** A fixture project as the script answers with it. */
export interface FixtureProject {
  /** The folder of the images the project is made of. */
  readonly images: string;
  /** The folder of the project; null at the stage `images`. */
  readonly project: string | null;
  readonly sections: readonly string[];
}

/** Whether an interpreter is there and has the server and all it imports, with the package of this checkout on its path. */
function runsServer(python: string, env: NodeJS.ProcessEnv): boolean {
  return spawnSync(python, ["-c", "import belljar.server"], { env: serverEnv(env, APP_ROOT), stdio: "ignore" }).status === 0;
}

/**
 * The interpreter a real server is run with outside the app: the one
 * `BELLJAR_PYTHON` names, or else the first of `python3` and `python` on the
 * path that can import the server. The user's home is not looked at.
 *
 * @throws When there is none.
 */
export function fixturePython(env: NodeJS.ProcessEnv = process.env): string {
  const named = env["BELLJAR_PYTHON"];
  if (named !== undefined && named !== "") {
    return named;
  }
  const found = ["python3", "python"].find((python) => runsServer(python, env));
  if (found === undefined) {
    throw new Error(
      "No Python to run the server with. Set BELLJAR_PYTHON to an interpreter that has the dependencies of python/ installed; neither python3 nor python on the path can import belljar.server.",
    );
  }
  return found;
}

/**
 * How the real server is run with a home of its own: as the app runs it,
 * with the interpreter of `fixturePython`, keeping its settings, its recent
 * projects, its models and its atlases under `home` and never in the user's.
 *
 * @throws When there is no interpreter.
 */
export function fixtureServer(home: string, env: NodeJS.ProcessEnv = process.env): ServerCommand {
  // A command set in place of the server's would make this a run against something else.
  const { BELLJAR_SERVER_COMMAND: _replaced, ...inherited } = env;
  return serverCommand({
    platform: process.platform,
    homeDir: home,
    appRoot: APP_ROOT,
    env: { ...inherited, BELLJAR_PYTHON: fixturePython(env), HOME: home, USERPROFILE: home },
    allowOverrides: true,
  });
}

function isFixtureProject(value: unknown): value is FixtureProject {
  return (
    isRecord(value) &&
    typeof value["images"] === "string" &&
    (value["project"] === null || typeof value["project"] === "string") &&
    Array.isArray(value["sections"]) &&
    value["sections"].every((stem) => typeof stem === "string")
  );
}

/**
 * Make a small synthetic project in an empty folder, with the script the
 * Python tests share their helpers with (`python/scripts/fixture_project.py`).
 * No model is run and nothing is downloaded.
 *
 * @param server - How the server is run, as `fixtureServer` gives it.
 * @param home - The home of that server: a step that is done stands for a server of that home alone.
 * @throws When the script fails, with what it wrote.
 */
export function makeFixtureProject(server: ServerCommand, home: string, folder: string, options: FixtureOptions): FixtureProject {
  const sizes = (["sections", "planes", "width", "height"] as const).flatMap((name) => {
    const value = options[name];
    return value === undefined ? [] : [`--${name}`, String(value)];
  });
  const env = { ...server.env, PYTHONPATH: [join(APP_ROOT, "python"), server.env["PYTHONPATH"] ?? ""].join(delimiter) };
  const ran = spawnSync(server.command, [SCRIPT, folder, "--stage", options.stage, "--belljar-home", join(home, ".belljar"), ...sizes], { env, encoding: "utf8" });
  if (ran.status !== 0) {
    throw new Error(`${server.command} could not make the fixture project: ${ran.error?.message ?? ran.stderr}`);
  }
  const made: unknown = JSON.parse(ran.stdout);
  if (!isFixtureProject(made)) {
    throw new Error(`The fixture script answered with something else than a project: ${ran.stdout}`);
  }
  return made;
}
