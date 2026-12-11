import { join } from "node:path";

import type { CallMethod, InvokeOutcome, Params, RunMethod, ShellApi } from "../api.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { flowBridge } from "./flow-bridge.mjs";
import { answeringShell } from "./scripted-shell.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");

export interface Harness {
  readonly shell: ShellApi;
  readonly client: RpcClient;
  /** The fetches asked of the server, in the order they were asked, each by its method and its age range. */
  readonly fetches: string[];
  /** The most fetches that waited for their answer at one time. */
  mostAtOnce(): number;
  close(): Promise<void>;
}

/** The window's side of the shell over a bridge and a client of its own, against the stand-in server. */
export function harness(env: Record<string, string> = {}): Harness {
  const client = new RpcClient({
    command: process.execPath,
    args: [FAKE_SERVER],
    env: { ...process.env, ...env },
    restartDelayMs: 10,
  });
  const bridge = flowBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => {
      client.start();
    },
    chooseFolder: () => Promise.resolve(null),
    readTileMeta: () => Promise.resolve({ tiles: "none" as const }),
  });
  const fetches: string[] = [];
  let atOnce = 0;
  let most = 0;
  async function answer(method: CallMethod | RunMethod, params?: Params): Promise<InvokeOutcome> {
    if (!method.endsWith(".fetch")) {
      return bridge(method, params);
    }
    const range = params?.["age_range"];
    fetches.push(typeof range === "string" ? `${method}:${range}` : method);
    atOnce += 1;
    most = Math.max(most, atOnce);
    try {
      return await bridge(method, params);
    } finally {
      atOnce -= 1;
    }
  }
  const shell: ShellApi = answeringShell(answer, {
    // One fetch runs at a time, so the reports of a method are those of its one run.
    onProgress(method, listener) {
      const told = (progress: { readonly method: string }): void => {
        if (progress.method === method) {
          listener({ current: 0, total: 0, message: "", section: null, started: false, ...progress });
        }
      };
      bridge.events.on("progress", told);
      return () => bridge.events.off("progress", told);
    },
    onCancel(method) {
      void bridge.cancelRuns(method);
    },
    onServerState(listener) {
      listener(client.status);
      client.on("status", listener);
      return () => client.off("status", listener);
    },
  });
  return {
    shell,
    client,
    fetches,
    mostAtOnce: () => most,
    async close() {
      client.killNow();
      await client.stop();
    },
  };
}

/** A waiting that ends when something holds, looked at each time `changed` is called. */
export function watcher(): { changed(): void; until(holds: () => boolean, what: string): Promise<void> } {
  const waiting = new Set<() => void>();
  return {
    changed() {
      for (const look of [...waiting]) {
        look();
      }
    },
    until(holds, what) {
      return new Promise<void>((resolve, reject) => {
        const timer = setTimeout(() => {
          waiting.delete(look);
          reject(new Error(`Never came about: ${what}`));
        }, 10_000);
        const look = (): void => {
          if (holds()) {
            clearTimeout(timer);
            waiting.delete(look);
            resolve();
          }
        };
        waiting.add(look);
        look();
      });
    },
  };
}
