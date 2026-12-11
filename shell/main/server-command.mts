import { delimiter, join } from "node:path";

/** What {@link serverCommand} decides from. */
export interface ServerCommandInput {
  readonly platform: NodeJS.Platform;
  readonly homeDir: string;
  /** The directory that holds `python/src`, where the `belljar` package is. */
  readonly appRoot: string;
  readonly env: NodeJS.ProcessEnv;
  /** Whether the overrides of the environment are honoured; a packaged app ignores them. */
  readonly allowOverrides: boolean;
  /** The interpreter of the environment the app builds and verifies, when there is one. */
  readonly builtPython?: string | null;
}

/** A command, its arguments and the environment it is run with. */
export interface ServerCommand {
  readonly command: string;
  readonly args: readonly string[];
  readonly env: NodeJS.ProcessEnv;
}

/** The interpreter of the environment earlier versions of the app kept in the user's home. */
export function environmentPython(platform: NodeJS.Platform, homeDir: string): string {
  const inEnvironment = platform === "win32" ? ["Scripts", "python.exe"] : ["bin", "python3"];
  return join(homeDir, ".belljar", "benv", ...inEnvironment);
}

function commandOverride(value: string | undefined): readonly [string, ...string[]] | null {
  if (value === undefined) {
    return null;
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(value);
  } catch {
    return null;
  }
  if (!Array.isArray(parsed) || !parsed.every((part): part is string => typeof part === "string")) {
    return null;
  }
  const [command, ...args] = parsed;
  return command === undefined ? null : [command, ...args];
}

/** The environment variables a server is run with: the package of this checkout on its path, and its output unbuffered UTF-8. */
export function serverEnv(env: NodeJS.ProcessEnv, appRoot: string): NodeJS.ProcessEnv {
  const inherited = env["PYTHONPATH"];
  const packageDir = join(appRoot, "python", "src");
  return {
    ...env,
    PYTHONPATH: inherited === undefined || inherited === "" ? packageDir : `${packageDir}${delimiter}${inherited}`,
    PYTHONUTF8: "1",
    PYTHONUNBUFFERED: "1",
  };
}

/**
 * How the server is run: `python -m belljar.server` with the interpreter of
 * the app's environment and the package of this checkout on its path. The
 * environment is the one the app builds, or without one the one earlier
 * versions keep in the user's home.
 *
 * Outside a packaged app, `BELLJAR_PYTHON` names another interpreter, and
 * `BELLJAR_SERVER_COMMAND`, a JSON array of a command and its arguments,
 * replaces the whole command.
 */
export function serverCommand(input: ServerCommandInput): ServerCommand {
  const { platform, homeDir, appRoot, env, allowOverrides, builtPython } = input;
  const childEnv = serverEnv(env, appRoot);
  const whole = allowOverrides ? commandOverride(env["BELLJAR_SERVER_COMMAND"]) : null;
  if (whole !== null) {
    const [command, ...args] = whole;
    return { command, args, env: childEnv };
  }
  const python = allowOverrides ? env["BELLJAR_PYTHON"] : undefined;
  return {
    command: python === undefined || python === "" ? (builtPython ?? environmentPython(platform, homeDir)) : python,
    args: ["-m", "belljar.server"],
    env: childEnv,
  };
}

/** Whether the environment names what is run as the server, so that the app's own environment is not what runs. */
export function isOverridden(env: NodeJS.ProcessEnv, allowOverrides: boolean): boolean {
  const python = env["BELLJAR_PYTHON"];
  return allowOverrides && (commandOverride(env["BELLJAR_SERVER_COMMAND"]) !== null || (python !== undefined && python !== ""));
}
