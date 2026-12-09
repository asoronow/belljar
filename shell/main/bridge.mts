import {
  SERVER_METHODS,
  SHELL_METHODS,
  isRecord,
  type Failure,
  type InvokeOutcome,
  type Method,
  type Params,
  type ServerMethod,
  type ShellMethod,
} from "../api.mjs";
import { RpcError, RpcTimeoutError, type CallOptions } from "./rpc-client.mjs";

export interface BridgeTargets {
  call(method: ServerMethod, params: Params | undefined, options: CallOptions): Promise<unknown>;
  restartServer(): void;
}

/**
 * How long each control method may take to be answered. The server answers
 * them at once unless a filesystem stalls it, and `system.status` once it has
 * imported torch. The fetches are jobs and have no limit.
 */
export const TIME_LIMITS_MS: Readonly<Partial<Record<ServerMethod, number>>> = {
  ping: 30_000,
  "config.get": 30_000,
  "models.status": 30_000,
  "atlas.status": 30_000,
  "system.status": 120_000,
};

/** Says what is wrong with the params of a request, or null when they fit the method. */
type ParamsCheck = (params: Params | undefined) => string | null;

const noParams: ParamsCheck = (params) =>
  params === undefined || Object.keys(params).length === 0 ? null : "This method takes no params";

/**
 * What each method open to the window accepts. Every method has an entry, so
 * one cannot be opened without saying what it takes.
 */
const PARAMS_CHECKS: Readonly<Record<Method, ParamsCheck>> = {
  ping: noParams,
  "config.get": noParams,
  "models.status": noParams,
  "atlas.status": noParams,
  "system.status": noParams,
  "models.fetch": noParams,
  "atlas.fetch": noParams,
  "shell.restartServer": noParams,
};

function isServerMethod(method: unknown): method is ServerMethod {
  return SERVER_METHODS.some((allowed) => allowed === method);
}

function isShellMethod(method: unknown): method is ShellMethod {
  return SHELL_METHODS.some((allowed) => allowed === method);
}

function failure(error: Failure): InvokeOutcome {
  return { ok: false, error };
}

/**
 * Carry out one request of the window. Only the methods of the allowlist
 * reach the server, and what comes back of a failure is its code and message:
 * the traceback the server attaches stays on this side.
 */
export async function invoke(targets: BridgeTargets, method: unknown, params: unknown): Promise<InvokeOutcome> {
  if (params !== undefined && !isRecord(params)) {
    return failure({ kind: "refused", code: -32602, message: "params must be an object of named values" });
  }
  if (!isShellMethod(method) && !isServerMethod(method)) {
    return failure({ kind: "refused", code: -32601, message: "This method is not open to the window" });
  }
  const problem = PARAMS_CHECKS[method](params);
  if (problem !== null) {
    return failure({ kind: "refused", code: -32602, message: problem });
  }
  if (isShellMethod(method)) {
    targets.restartServer();
    return { ok: true, result: null };
  }
  try {
    const timeoutMs = TIME_LIMITS_MS[method];
    const options = timeoutMs === undefined ? {} : { timeoutMs };
    return { ok: true, result: await targets.call(method, undefined, options) };
  } catch (error) {
    if (error instanceof RpcError) {
      return failure({ kind: "failed", code: error.code, message: error.message });
    }
    if (error instanceof RpcTimeoutError) {
      return failure({ kind: "unavailable", code: null, message: "The server did not answer in time" });
    }
    return failure({ kind: "unavailable", code: null, message: "The server is not running" });
  }
}
