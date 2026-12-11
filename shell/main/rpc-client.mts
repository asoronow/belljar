import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { EventEmitter } from "node:events";
import type { Readable } from "node:stream";
import { StringDecoder } from "node:string_decoder";

import { isRecord, type JobProgress, type Params, type ServerStatus } from "../api.mjs";

/** How an {@link RpcClient} runs its server and how patient it is with it. */
export interface RpcClientOptions {
  readonly command: string;
  readonly args: readonly string[];
  readonly env?: NodeJS.ProcessEnv;
  readonly cwd?: string;
  /** Asked each time a server is started, for a command that can change between starts; it stands in for the one above. */
  readonly commandNow?: () => { readonly command: string; readonly args: readonly string[]; readonly env?: NodeJS.ProcessEnv };
  /** Restarts allowed within `restartWindowMs` before the server counts as failed. */
  readonly maxRestarts?: number;
  readonly restartWindowMs?: number;
  readonly restartDelayMs?: number;
  /**
   * How long a started server has to answer its first ping. One that has
   * not by then is killed, and started again as one that died is.
   */
  readonly startTimeoutMs?: number;
  /** The longest line, in characters, that is kept while waiting for its end. */
  readonly maxLineLength?: number;
  /** How long `stop` waits for the server to exit by itself after `shutdown`. */
  readonly shutdownGraceMs?: number;
  /** How long `stop` then waits after asking the process to terminate before killing it. */
  readonly killGraceMs?: number;
}

/** The server answered a request with a JSON-RPC error. */
export class RpcError extends Error {
  readonly code: number;
  readonly data: unknown;

  constructor(code: number, message: string, data: unknown) {
    super(message);
    this.name = "RpcError";
    this.code = code;
    this.data = data;
  }
}

/** The request has no server to go to, or the server ended before answering it. */
export class ServerGoneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ServerGoneError";
  }
}

/** The server did not answer a request within the time the caller gave it. */
export class RpcTimeoutError extends Error {
  constructor(method: string, timeoutMs: number) {
    super(`${method} was not answered within ${String(timeoutMs)} ms`);
    this.name = "RpcTimeoutError";
  }
}

/** The limits and listeners of one request. */
export interface CallOptions {
  /**
   * Reject the call when it has not been answered by then. For the control
   * methods, which the server answers at once; a job runs as long as it takes
   * and is given none.
   */
  readonly timeoutMs?: number;
  /** Told each report the server sends of this request while it is not answered. */
  readonly onProgress?: (progress: JobProgress) => void;
}

/** A request that is sent: its id and the promise of its answer. */
export interface RpcRequest {
  readonly id: number;
  readonly result: Promise<unknown>;
}

interface Pending {
  readonly method: string;
  readonly resolve: (result: unknown) => void;
  readonly reject: (error: Error) => void;
  readonly timer: NodeJS.Timeout | null;
  readonly onProgress: ((progress: JobProgress) => void) | undefined;
}

interface RpcClientEvents {
  status: [status: ServerStatus];
  log: [line: string];
  /** The params of a `log` notification: the lines the server logged while it is followed. */
  serverLog: [answer: unknown];
}

const MAX_LINE_LENGTH = 16 * 1024 * 1024;

/**
 * Call `take` with each line of a stream. A line that grows past `maxLength`
 * characters without ending is given up: what is kept of it is let go, the
 * rest of it is passed over as it comes, and `overflow` is told once.
 */
function onLines(stream: Readable, maxLength: number, take: (line: string) => void, overflow: () => void): void {
  const decoder = new StringDecoder("utf8");
  let unfinished = "";
  let dropping = false;
  stream.on("data", (chunk: Buffer) => {
    const pieces = decoder.write(chunk).split("\n");
    const last = pieces.pop() ?? "";
    for (const piece of pieces) {
      if (dropping) {
        dropping = false;
      } else {
        take(unfinished + piece);
      }
      unfinished = "";
    }
    if (dropping) {
      return;
    }
    unfinished += last;
    if (unfinished.length > maxLength) {
      unfinished = "";
      dropping = true;
      overflow();
    }
  });
  stream.on("end", () => {
    const rest = unfinished + decoder.end();
    unfinished = "";
    if (rest.length > 0 && !dropping) {
      take(rest);
    }
  });
}

function nullable<T>(value: unknown, is: (value: unknown) => value is T): T | null {
  return is(value) ? value : null;
}

const isString = (value: unknown): value is string => typeof value === "string";
const isNumber = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);

/**
 * Runs the JSON-RPC server as a child process and speaks to it over its
 * standard streams, one JSON object per line.
 */
export class RpcClient extends EventEmitter<RpcClientEvents> {
  readonly #options: RpcClientOptions;
  readonly #maxRestarts: number;
  readonly #restartWindowMs: number;
  readonly #restartDelayMs: number;
  readonly #startTimeoutMs: number;
  readonly #shutdownGraceMs: number;
  readonly #killGraceMs: number;

  #child: ChildProcessWithoutNullStreams | null = null;
  #status: ServerStatus = "stopped";
  #nextId = 1;
  readonly #pending = new Map<number, Pending>();
  #restartTimes: number[] = [];
  #restartTimer: NodeJS.Timeout | null = null;
  #stopping: Promise<void> | null = null;
  #onEnded: (() => void) | null = null;
  #killed = false;

  constructor(options: RpcClientOptions) {
    super();
    this.#options = options;
    this.#maxRestarts = options.maxRestarts ?? 3;
    this.#restartWindowMs = options.restartWindowMs ?? 60_000;
    this.#restartDelayMs = options.restartDelayMs ?? 500;
    this.#startTimeoutMs = options.startTimeoutMs ?? 30_000;
    this.#shutdownGraceMs = options.shutdownGraceMs ?? 5_000;
    this.#killGraceMs = options.killGraceMs ?? 2_000;
  }

  /** How the server stands. */
  get status(): ServerStatus {
    return this.#status;
  }

  /** The process id of the server; null while none runs. */
  get pid(): number | null {
    return this.#child?.pid ?? null;
  }

  /**
   * Start the server unless it is running. A failed server is given its full
   * number of restarts again. Nothing is started after `killNow`.
   */
  start(): void {
    if (this.#killed || this.#child !== null || this.#stopping !== null) {
      return;
    }
    this.#clearRestartTimer();
    this.#restartTimes = [];
    this.#launch("starting");
  }

  /** Send a request; the id is that of the request, as `cancel` takes it. */
  request(method: string, params?: Params, options: CallOptions = {}): RpcRequest {
    const id = this.#nextId++;
    const child = this.#child;
    if (child === null || this.#stopping !== null || !child.stdin.writable) {
      return { id, result: Promise.reject(new ServerGoneError("The server is not running")) };
    }
    const { timeoutMs, onProgress } = options;
    const result = new Promise<unknown>((resolve, reject) => {
      const timer =
        timeoutMs === undefined
          ? null
          : setTimeout(() => {
              this.#take(id)?.reject(new RpcTimeoutError(method, timeoutMs));
            }, timeoutMs);
      this.#pending.set(id, { method, resolve, reject, timer, onProgress });
    });
    const frame = params === undefined ? { jsonrpc: "2.0", id, method } : { jsonrpc: "2.0", id, method, params };
    child.stdin.write(`${JSON.stringify(frame)}\n`, (error) => {
      if (error != null) {
        this.#take(id)?.reject(new ServerGoneError(`The request could not be sent (${error.message})`));
      }
    });
    return { id, result };
  }

  /** Send a request and wait for its answer. */
  call(method: string, params?: Params, options: CallOptions = {}): Promise<unknown> {
    return this.request(method, params, options).result;
  }

  /**
   * Ask the server to shut down and see that its process ends: it is
   * terminated when it has not exited after `shutdownGraceMs`, and killed
   * `killGraceMs` after that. Calls still waiting are rejected.
   */
  stop(): Promise<void> {
    if (this.#stopping !== null) {
      return this.#stopping;
    }
    this.#clearRestartTimer();
    const child = this.#child;
    if (child === null) {
      this.#setStatus("stopped");
      return Promise.resolve();
    }
    this.#stopping = new Promise<void>((resolve) => {
      const terminate = setTimeout(() => {
        child.kill();
      }, this.#shutdownGraceMs);
      const kill = setTimeout(() => {
        child.kill("SIGKILL");
        // A descendant that inherited the pipes would keep them, and the wait, open.
        child.stdout.destroy();
        child.stderr.destroy();
      }, this.#shutdownGraceMs + this.#killGraceMs);
      this.#onEnded = () => {
        clearTimeout(terminate);
        clearTimeout(kill);
        this.#onEnded = null;
        this.#stopping = null;
        resolve();
      };
    });
    const stopping = this.#stopping;
    child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: this.#nextId++, method: "shutdown" })}\n`);
    child.stdin.end();
    return stopping;
  }

  /**
   * End the process at once, without a word to it; for when the caller cannot
   * wait. It is the last thing the client does: no server is started after it,
   * by a restart or on request.
   */
  killNow(): void {
    this.#killed = true;
    this.#clearRestartTimer();
    if (this.#child === null) {
      this.#setStatus("stopped");
    } else {
      this.#child.kill("SIGKILL");
    }
  }

  #launch(status: "starting" | "restarting"): void {
    this.#setStatus(status);
    const { cwd } = this.#options;
    const { command, args, env } = this.#options.commandNow?.() ?? this.#options;
    const child = spawn(command, [...args], {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      ...(env === undefined ? {} : { env }),
      ...(cwd === undefined ? {} : { cwd }),
    });
    this.#child = child;

    let ended = false;
    const end = (spawned: boolean, reason: string): void => {
      if (!ended) {
        ended = true;
        this.#childEnded(child, spawned, reason);
      }
    };
    child.on("error", (error) => {
      // Without a pid the process never started and no "close" follows. With one, the
      // error is of a signal that could not be sent, and the process is still there.
      if (child.pid === undefined) {
        end(false, error.message);
      } else {
        this.emit("log", `Server process error: ${error.message}`);
      }
    });
    // "close" and not "exit": the answers the server wrote last are read before the calls
    // still waiting are given up.
    child.once("close", (code, signal) => {
      end(true, signal === null ? `exit status ${String(code)}` : `signal ${signal}`);
    });
    // A write that fails is reported to the call that made it; without a listener the
    // same failure would be thrown.
    child.stdin.on("error", () => undefined);
    const maxLength = this.#options.maxLineLength ?? MAX_LINE_LENGTH;
    const tooLong = (stream: string) => (): void => {
      this.emit("log", `A line of the server's ${stream} is longer than ${String(maxLength)} characters and is dropped`);
    };
    onLines(child.stdout, maxLength, (line) => this.#takeFrame(line), tooLong("output"));
    onLines(child.stderr, maxLength, (line) => this.emit("log", line), tooLong("log"));

    this.call("ping", undefined, { timeoutMs: this.#startTimeoutMs }).then(
      () => {
        if (this.#child === child && this.#stopping === null) {
          this.#setStatus("ready");
        }
      },
      (error: unknown) => {
        // A server that is there and does not answer will not start answering: it is ended
        // here, and its end starts the next one while restarts are left.
        if (error instanceof RpcTimeoutError && this.#child === child && this.#stopping === null) {
          this.emit("log", `The server did not answer within ${String(this.#startTimeoutMs)} ms of starting`);
          child.kill("SIGKILL");
        }
      },
    );
  }

  #childEnded(child: ChildProcessWithoutNullStreams, spawned: boolean, reason: string): void {
    if (this.#child !== child) {
      return;
    }
    this.#child = null;
    const gone = new ServerGoneError(`The server ended (${reason})`);
    for (const id of [...this.#pending.keys()]) {
      this.#take(id)?.reject(gone);
    }

    if (this.#onEnded !== null || this.#killed) {
      this.#setStatus("stopped");
      this.#onEnded?.();
      return;
    }
    this.emit("log", `The server ended (${reason})`);
    const now = Date.now();
    this.#restartTimes = this.#restartTimes.filter((time) => now - time < this.#restartWindowMs);
    if (!spawned || this.#restartTimes.length >= this.#maxRestarts) {
      this.#setStatus("failed");
      return;
    }
    this.#restartTimes.push(now);
    this.#setStatus("restarting");
    this.#restartTimer = setTimeout(() => {
      this.#restartTimer = null;
      this.#launch("restarting");
    }, this.#restartDelayMs);
  }

  #takeFrame(line: string): void {
    if (line.trim().length === 0) {
      return;
    }
    let frame: unknown;
    try {
      frame = JSON.parse(line);
    } catch {
      this.emit("log", `Not a frame: ${line}`);
      return;
    }
    if (!isRecord(frame)) {
      this.emit("log", `Not a frame: ${line}`);
      return;
    }
    if (typeof frame["method"] === "string") {
      if (frame["method"] === "progress") {
        this.#takeProgress(frame["params"]);
      } else if (frame["method"] === "log") {
        this.emit("serverLog", frame["params"]);
      }
      return;
    }
    const id = frame["id"];
    const pending = typeof id === "number" ? this.#take(id) : undefined;
    if (pending === undefined) {
      if (isRecord(frame["error"])) {
        this.emit("log", `Error without a request: ${line}`);
      }
      return;
    }
    const error = frame["error"];
    if (isRecord(error)) {
      pending.reject(
        new RpcError(
          isNumber(error["code"]) ? error["code"] : -32603,
          isString(error["message"]) ? error["message"] : "The request failed",
          error["data"],
        ),
      );
    } else {
      pending.resolve(frame["result"]);
    }
  }

  #takeProgress(params: unknown): void {
    if (!isRecord(params)) {
      return;
    }
    const { id, current, total } = params;
    const pending = typeof id === "number" ? this.#pending.get(id) : undefined;
    if (typeof id !== "number" || pending === undefined || !isNumber(current) || !isNumber(total)) {
      return;
    }
    pending.onProgress?.({
      current,
      total,
      message: isString(params["message"]) ? params["message"] : "",
      section: nullable(params["section"], isString),
      started: params["started"] === true,
    });
  }

  /** Take a request out of those waiting, with its time limit, to settle it once. */
  #take(id: number): Pending | undefined {
    const pending = this.#pending.get(id);
    if (pending !== undefined) {
      this.#pending.delete(id);
      if (pending.timer !== null) {
        clearTimeout(pending.timer);
      }
    }
    return pending;
  }

  #setStatus(status: ServerStatus): void {
    if (this.#status !== status) {
      this.#status = status;
      this.emit("status", status);
    }
  }

  #clearRestartTimer(): void {
    if (this.#restartTimer !== null) {
      clearTimeout(this.#restartTimer);
      this.#restartTimer = null;
    }
  }
}
