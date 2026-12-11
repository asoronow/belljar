import { spawn } from "node:child_process";

/** How a command is run. */
export interface RunOptions {
  readonly env: NodeJS.ProcessEnv;
  readonly signal?: AbortSignal;
  readonly timeoutMs?: number;
  /** Told each whole line the command writes, as it writes it. */
  onLine?(line: string): void;
}

/** How a command ended. */
export interface Ran {
  /** The exit status; null when the command could not be started or a signal ended it. */
  readonly status: number | null;
  /** The end of what the command wrote, for the record of a failure. */
  readonly tail: string;
}

const TAIL_LENGTH = 4000;

/**
 * Run a command to its end. The command and each of its arguments are given
 * to the system as they are: no shell reads them.
 */
export function run(command: string, args: readonly string[], options: RunOptions): Promise<Ran> {
  return new Promise((resolve) => {
    let tail = "";
    let unfinished = "";
    const keep = (chunk: Buffer): void => {
      const text = chunk.toString("utf8");
      tail = (tail + text).slice(-TAIL_LENGTH);
      if (options.onLine !== undefined) {
        const lines = (unfinished + text).split(/\r?\n|\r/);
        unfinished = lines.pop() ?? "";
        for (const line of lines) {
          options.onLine(line);
        }
      }
    };
    const child = spawn(command, [...args], {
      env: options.env,
      shell: false,
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"],
      ...(options.signal === undefined ? {} : { signal: options.signal }),
      ...(options.timeoutMs === undefined ? {} : { timeout: options.timeoutMs }),
    });
    child.stdout.on("data", keep);
    child.stderr.on("data", keep);
    let settled = false;
    const settle = (status: number | null, said: string): void => {
      if (!settled) {
        settled = true;
        resolve({ status, tail: said });
      }
    };
    child.on("error", (error) => {
      settle(null, `${tail}\n${error.message}`.trim());
    });
    child.on("close", (status) => {
      settle(status, tail);
    });
  });
}
