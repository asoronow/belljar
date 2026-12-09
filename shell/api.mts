export type ServerStatus = "stopped" | "starting" | "ready" | "restarting" | "failed";

/**
 * A state of the server with its place in the order the states were entered,
 * so that one read on request cannot pass for newer than one pushed since.
 */
export interface StampedStatus {
  readonly sequence: number;
  readonly status: ServerStatus;
}

/** The channels between the window and the main process; the preload spells them out again. */
export const CHANNELS = {
  invoke: "belljar:invoke",
  progress: "belljar:progress",
  serverState: "belljar:server-state",
} as const;

export type RequestId = string | number;

export interface Progress {
  readonly id: RequestId;
  readonly method: string;
  readonly current: number;
  readonly total: number;
  readonly message: string;
  readonly section: string | null;
  readonly etaSeconds: number | null;
}

export const SERVER_METHODS = [
  "ping",
  "config.get",
  "models.status",
  "atlas.status",
  "system.status",
  "models.fetch",
  "atlas.fetch",
] as const;

export const SHELL_METHODS = ["shell.restartServer"] as const;

export type ServerMethod = (typeof SERVER_METHODS)[number];
export type ShellMethod = (typeof SHELL_METHODS)[number];
export type Method = ServerMethod | ShellMethod;

export type Params = Readonly<Record<string, unknown>>;

export type FailureKind = "refused" | "unavailable" | "failed";

export interface Failure {
  readonly kind: FailureKind;
  readonly code: number | null;
  readonly message: string;
}

export type InvokeOutcome =
  | { readonly ok: true; readonly result: unknown }
  | { readonly ok: false; readonly error: Failure };

export type Unsubscribe = () => void;

export interface ShellApi {
  invoke(method: Method, params?: Params): Promise<InvokeOutcome>;
  onProgress(listener: (progress: Progress) => void): Unsubscribe;
  /** The listener is first called with the state at the time of subscribing. */
  onServerState(listener: (status: ServerStatus) => void): Unsubscribe;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
