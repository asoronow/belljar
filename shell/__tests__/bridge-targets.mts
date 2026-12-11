import type { FolderPurpose, InvokeOutcome, Params, ProgressFrame } from "../api.mjs";
import type { BridgeTargets, RequestId } from "../main/bridge.mjs";
import { flowBridge, type FlowBridge } from "./flow-bridge.mjs";
import type { CallOptions } from "../main/rpc-client.mjs";
import type { TileMeta } from "../main/tiles.mjs";

/** What recording targets keep of the calls a bridge makes, and the answers a test sets for them. */
export interface Recorded {
  readonly calls: [string, Params | undefined][];
  readonly limits: Map<string, CallOptions>;
  readonly cancelled: RequestId[];
  /** The reports sent to the window. */
  readonly reports: ProgressFrame[];
  readonly dialogs: FolderPurpose[];
  restarts: number;
  /** What the folder dialog answers with. */
  chosen: string | null;
  readonly metas: (readonly [string, string] | readonly [string, string, string])[];
  /** What is read as the meta of the tiles of a section. */
  meta: TileMeta;
  /** The paths moved to the trash, in order. */
  readonly trashed: string[];
  /** The paths the trash refuses. */
  readonly untrashable: Set<string>;
}

/** Targets that record what the bridge asks of them; the ids of the requests count up from 1. */
export function targets(
  answer: (method: string, params: Params | undefined) => Promise<unknown> = () => Promise.resolve("answered"),
): BridgeTargets & Recorded {
  let nextId = 1;
  const recorded: BridgeTargets & Recorded = {
    calls: [],
    limits: new Map(),
    cancelled: [],
    reports: [],
    dialogs: [],
    restarts: 0,
    chosen: null,
    metas: [],
    meta: { tiles: "none" },
    trashed: [],
    untrashable: new Set(),
    trash(path) {
      if (recorded.untrashable.has(path)) {
        return Promise.reject(new Error("refused"));
      }
      recorded.trashed.push(path);
      return Promise.resolve();
    },
    request(method, params, options) {
      recorded.calls.push([method, params]);
      recorded.limits.set(method, options);
      return { id: nextId++, result: answer(method, params) };
    },
    cancel(id) {
      recorded.cancelled.push(id);
      return Promise.resolve({ cancelled: true });
    },
    report(frame) {
      recorded.reports.push(frame);
    },
    restartServer() {
      recorded.restarts += 1;
    },
    chooseFolder(purpose) {
      recorded.dialogs.push(purpose);
      return Promise.resolve(recorded.chosen);
    },
    readTileMeta(folder, stem, image) {
      recorded.metas.push(image === "detection" ? [folder, stem, image] : [folder, stem]);
      return Promise.resolve(recorded.meta);
    },
  };
  return recorded;
}

/** Carry out one request through a bridge of its own. */
export function invoke(server: BridgeTargets, method: unknown, params: unknown): Promise<InvokeOutcome> {
  return flowBridge(server)(method, params);
}

/** A bridge through which the user has chosen each of the folders in a dialog. */
export async function bridgeWithChosen(server: BridgeTargets & Recorded, folders: readonly string[]): Promise<FlowBridge> {
  const bridge = flowBridge(server);
  const before = server.chosen;
  for (const folder of folders) {
    server.chosen = folder;
    await bridge("shell.chooseFolder", { purpose: "project" });
  }
  server.chosen = before;
  server.dialogs.length = 0;
  return bridge;
}

/** Carry out one request through a bridge in which the folders the params name were chosen. */
export async function invokeChosen(server: BridgeTargets & Recorded, method: unknown, params: unknown): Promise<InvokeOutcome> {
  const given: unknown[] = typeof params === "object" && params !== null ? Object.values(params) : [];
  // The folders of an older version are named one level down.
  const named = given.flatMap((value) => (typeof value === "object" && value !== null ? Object.values(value) : [value]));
  const folders = named.filter((value): value is string => typeof value === "string" && value.startsWith("/"));
  return (await bridgeWithChosen(server, folders))(method, params);
}

/** A job whose result the test settles. */
export interface HeldJob {
  readonly result: Promise<unknown>;
  finish(value: unknown): void;
  fail(error: Error): void;
}

/** Make a job that is answered when the test says so. */
export function heldJob(): HeldJob {
  let finish: (value: unknown) => void = () => undefined;
  let fail: (error: Error) => void = () => undefined;
  const result = new Promise<unknown>((resolve, reject) => {
    finish = resolve;
    fail = reject;
  });
  return { result, finish: (value) => finish(value), fail: (error) => fail(error) };
}
