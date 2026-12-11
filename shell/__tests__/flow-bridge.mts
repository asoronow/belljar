import { EventEmitter } from "node:events";

import { RUN_METHODS, isRecord, type InvokeOutcome, type JobProgress, type RunMethod } from "../api.mjs";
import { createBridge, type BridgeTargets } from "../main/bridge.mjs";

/** A report of a run, with the method the run is of. */
export interface Progress extends JobProgress {
  readonly method: string;
}

/**
 * A bridge as the flows drive it: one call for every method, the runs among
 * them started under tokens of its own, with their reports told as events.
 */
export interface FlowBridge {
  (method: unknown, params: unknown): Promise<InvokeOutcome>;
  /** Stop the runs of a method that are under way; answered with how many there were. */
  cancelRuns(method: RunMethod): Promise<InvokeOutcome>;
  knowsFolder(folder: string): boolean;
  on(event: "progress", listener: (progress: Progress) => void): void;
  once(event: "progress", listener: (progress: Progress) => void): void;
  /** Emits "progress" for each report of a run. */
  readonly events: EventEmitter;
}

function isRunMethod(method: unknown): method is RunMethod {
  return RUN_METHODS.some((run) => run === method);
}

/** Make a bridge over targets that tells the reports of its runs as events. */
export function flowBridge(targets: Omit<BridgeTargets, "report">): FlowBridge {
  const events = new EventEmitter();
  const running = new Map<string, RunMethod>();
  let tokens = 0;
  const bridge = createBridge({
    ...targets,
    report: ({ token, ...progress }) => {
      events.emit("progress", { ...progress, method: running.get(token) ?? "" });
    },
  });

  async function cancelRuns(method: RunMethod): Promise<InvokeOutcome> {
    const tokensOf = [...running].filter(([, run]) => run === method).map(([token]) => token);
    await Promise.all(tokensOf.map((token) => bridge.cancel(token)));
    return { ok: true, result: { cancelled: tokensOf.length } };
  }

  const call = async (method: unknown, params: unknown): Promise<InvokeOutcome> => {
    if (method === "shell.cancel" && isRecord(params) && isRunMethod(params["method"])) {
      return cancelRuns(params["method"]);
    }
    if (!isRunMethod(method)) {
      return bridge(method, params);
    }
    const token = `run-${String(++tokens)}`;
    running.set(token, method);
    try {
      return await bridge.run(token, method, params);
    } finally {
      running.delete(token);
    }
  };
  return Object.assign(call, {
    cancelRuns,
    knowsFolder: (folder: string) => bridge.knowsFolder(folder),
    on: (event: "progress", listener: (progress: Progress) => void) => {
      events.on(event, listener);
    },
    once: (event: "progress", listener: (progress: Progress) => void) => {
      events.once(event, listener);
    },
    events,
  });
}
