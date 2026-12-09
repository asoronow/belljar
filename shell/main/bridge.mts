import {
  SERVER_METHODS,
  SHELL_METHODS,
  isRecord,
  type Failure,
  type InvokeOutcome,
  type Params,
  type ServerMethod,
  type ShellMethod,
} from "../api.mjs";
import { RpcError } from "./rpc-client.mjs";

export interface BridgeTargets {
  call(method: ServerMethod, params?: Params): Promise<unknown>;
  restartServer(): void;
}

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
  if (isShellMethod(method)) {
    targets.restartServer();
    return { ok: true, result: null };
  }
  if (!isServerMethod(method)) {
    return failure({ kind: "refused", code: -32601, message: "This method is not open to the window" });
  }
  try {
    return { ok: true, result: await targets.call(method, params) };
  } catch (error) {
    if (error instanceof RpcError) {
      return failure({ kind: "failed", code: error.code, message: error.message });
    }
    return failure({ kind: "unavailable", code: null, message: "The server is not running" });
  }
}
