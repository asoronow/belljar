import { existsSync } from "node:fs";
import path from "node:path";

import type { IPty } from "node-pty";

import { isRecord, type ConsoleSize, type ConsoleState } from "../api.mjs";
import type { ServerCommand } from "./server-command.mjs";

/** The size a shell is started at when the window names none it can have. */
const DEFAULT_SIZE: ConsoleSize = { cols: 80, rows: 24 };
const MOST_CELLS = 1000;

/** The variable the `belljar` command of the console reads its interpreter from. */
export const CONSOLE_PYTHON = "BELLJAR_CONSOLE_PYTHON";

/** The folder of the `belljar` command the console offers where the environment has none of its own. */
export function consoleCommands(appRoot: string): string {
  return path.join(appRoot, "shell", "console-bin");
}

/** The size the window asks for, or null when it is not one a terminal can have. */
export function consoleSize(value: unknown): ConsoleSize | null {
  if (!isRecord(value)) {
    return null;
  }
  const { cols, rows } = value;
  const fits = (cells: unknown): cells is number => typeof cells === "number" && Number.isInteger(cells) && cells >= 1 && cells <= MOST_CELLS;
  return fits(cols) && fits(rows) ? { cols, rows } : null;
}

/** The program the console runs, with its arguments. */
export interface ConsoleShell {
  readonly file: string;
  readonly args: readonly string[];
}

/**
 * The shell of the console: PowerShell on Windows, elsewhere the shell the
 * user logs in with.
 *
 * @remarks It is run as an interactive shell and not as a login one: the
 * profile of a login shell on macOS puts the folders of the system before
 * everything else on the path, where `python3` is the system's and not the app's.
 */
export function consoleShell(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): ConsoleShell {
  if (platform === "win32") {
    return { file: "powershell.exe", args: ["-NoLogo"] };
  }
  const named = env["SHELL"];
  return { file: named === undefined || named === "" ? (platform === "darwin" ? "/bin/zsh" : "/bin/sh") : named, args: [] };
}

/** What {@link consoleEnv} is told. */
export interface ConsoleEnvInput {
  readonly platform: NodeJS.Platform;
  /** The environment of the app, which the shell is given otherwise unchanged. */
  readonly env: NodeJS.ProcessEnv;
  /** How the server is run: its interpreter is that of the app's Python environment. */
  readonly server: ServerCommand;
  /** The folder of {@link consoleCommands}. */
  readonly commands: string;
}

/**
 * The environment of the shell: that of the app, with the folder of the
 * environment's interpreter first on the path and the `belljar` command of
 * the console after it, and the package on Python's path as the server has
 * it. The environment's own `belljar`, where it has one, is the one found.
 */
export function consoleEnv({ platform, env, server, commands }: ConsoleEnvInput): NodeJS.ProcessEnv {
  const paths = platform === "win32" ? path.win32 : path.posix;
  // Windows reads the variable whatever its case, and usually spells it `Path`.
  const key = platform === "win32" ? (Object.keys(env).find((name) => name.toUpperCase() === "PATH") ?? "Path") : "PATH";
  const inherited = env[key];
  const first = [paths.dirname(server.command), commands];
  return {
    ...env,
    [key]: (inherited === undefined || inherited === "" ? first : [...first, inherited]).join(paths.delimiter),
    PYTHONPATH: server.env["PYTHONPATH"],
    [CONSOLE_PYTHON]: server.command,
  };
}

/** What a console is made over. */
export interface ConsoleOptions {
  readonly platform: NodeJS.Platform;
  /** The folder the shell starts in. */
  readonly homeDir: string;
  readonly env: NodeJS.ProcessEnv;
  /** The directory that holds `python/` and `shell/`. */
  readonly appRoot: string;
  /** How the server is run when asked. */
  server(): ServerCommand;
  /** Told what the shell writes. */
  onData(data: string): void;
  /** Told when the shell ended by itself. */
  onExit(): void;
}

/**
 * The one shell of the console, in a pseudoterminal of the main process.
 *
 * @remarks At most one shell runs. One that `restart` or `kill` ends is not
 * reported as ended.
 */
export interface Console {
  /** Start the shell, or answer `running` when one runs. Nothing is started while the environment's interpreter is not there. */
  start(size: ConsoleSize | null): Promise<ConsoleState>;
  /** Send what the user typed to the shell that runs. */
  write(data: string): void;
  /** Tell the shell that runs the size of its terminal. */
  resize(size: ConsoleSize): void;
  /** End the shell and start another. */
  restart(size: ConsoleSize | null): Promise<ConsoleState>;
  /** End the shell without reporting it as ended. */
  kill(): void;
}

/** Make the console; no shell runs until it is started. */
export function createConsole(options: ConsoleOptions): Console {
  let running: IPty | null = null;
  let starting: Promise<ConsoleState> | null = null;

  async function spawnShell(size: ConsoleSize): Promise<ConsoleState> {
    const server = options.server();
    if (!path.isAbsolute(server.command) || !existsSync(server.command)) {
      return "unavailable";
    }
    const shell = consoleShell(options.platform, options.env);
    let started: IPty;
    try {
      // Loaded when first asked for: the app starts on a machine the library has no binary for.
      const { spawn } = await import("node-pty");
      started = spawn(shell.file, [...shell.args], {
        name: "xterm-256color",
        cols: size.cols,
        rows: size.rows,
        cwd: options.homeDir,
        env: consoleEnv({ platform: options.platform, env: options.env, server, commands: consoleCommands(options.appRoot) }),
      });
    } catch {
      return "failed";
    }
    running = started;
    started.onData((data) => {
      if (running === started) {
        options.onData(data);
      }
    });
    started.onExit(() => {
      if (running === started) {
        running = null;
        options.onExit();
      }
    });
    return "running";
  }

  function start(size: ConsoleSize | null): Promise<ConsoleState> {
    if (running !== null) {
      return Promise.resolve("running");
    }
    starting ??= spawnShell(size ?? DEFAULT_SIZE).finally(() => {
      starting = null;
    });
    return starting;
  }

  function kill(): void {
    const ended = running;
    running = null;
    try {
      ended?.kill();
    } catch {
      // The shell has ended already.
    }
  }

  return {
    start,
    write(data) {
      running?.write(data);
    },
    resize(size) {
      try {
        running?.resize(size.cols, size.rows);
      } catch {
        // The shell ended as its window changed size.
      }
    },
    async restart(size) {
      await starting;
      kill();
      return start(size);
    },
    kill,
  };
}
