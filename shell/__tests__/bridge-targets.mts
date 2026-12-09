import type { FolderPurpose, InvokeOutcome, Params, RequestId } from "../api.mjs";
import { createBridge, type BridgeTargets } from "../main/bridge.mjs";
import type { CallOptions } from "../main/rpc-client.mjs";

export interface Recorded {
  readonly calls: [string, Params | undefined][];
  readonly limits: Map<string, CallOptions>;
  readonly cancelled: RequestId[];
  readonly dialogs: FolderPurpose[];
  restarts: number;
  /** What the folder dialog answers with. */
  chosen: string | null;
}

/** Targets that record what the bridge asks of them; the ids of the requests count up from 1. */
export function targets(
  answer: (method: string) => Promise<unknown> = () => Promise.resolve("answered"),
): BridgeTargets & Recorded {
  let nextId = 1;
  const recorded: BridgeTargets & Recorded = {
    calls: [],
    limits: new Map(),
    cancelled: [],
    dialogs: [],
    restarts: 0,
    chosen: null,
    request(method, params, options) {
      recorded.calls.push([method, params]);
      recorded.limits.set(method, options);
      return { id: nextId++, result: answer(method) };
    },
    cancel(id) {
      recorded.cancelled.push(id);
      return Promise.resolve({ cancelled: true });
    },
    restartServer() {
      recorded.restarts += 1;
    },
    chooseFolder(purpose) {
      recorded.dialogs.push(purpose);
      return Promise.resolve(recorded.chosen);
    },
  };
  return recorded;
}

/** Carry out one request through a bridge of its own. */
export function invoke(server: BridgeTargets, method: unknown, params: unknown): Promise<InvokeOutcome> {
  return createBridge(server)(method, params);
}

export interface HeldJob {
  readonly result: Promise<unknown>;
  finish(value: unknown): void;
  fail(error: Error): void;
}

/** A job that is answered when the test says so. */
export function heldJob(): HeldJob {
  let finish: (value: unknown) => void = () => undefined;
  let fail: (error: Error) => void = () => undefined;
  const result = new Promise<unknown>((resolve, reject) => {
    finish = resolve;
    fail = reject;
  });
  return { result, finish: (value) => finish(value), fail: (error) => fail(error) };
}
