import assert from "node:assert/strict";
import { createRequire, Module } from "node:module";
import { join } from "node:path";
import { test } from "node:test";

import { CHANNELS, type Progress, type ServerStatus, type ShellApi, type StampedStatus } from "../api.mjs";

const require = createRequire(import.meta.url);
const PRELOAD = join(import.meta.dirname, "..", "preload", "preload.cjs");
const ELECTRON = require.resolve("electron");

type Listener = (event: object, payload: unknown) => void;

interface Deferred {
  readonly channel: string;
  readonly args: readonly unknown[];
  resolve(value: unknown): void;
}

/** The two modules of electron the preload uses, recording what it does with them. */
class FakeElectron {
  readonly listeners = new Map<string, Listener[]>();
  readonly invocations: Deferred[] = [];
  exposed: { readonly name: string; readonly api: unknown } | null = null;

  readonly ipcRenderer = {
    on: (channel: string, listener: Listener): void => {
      this.listeners.set(channel, [...(this.listeners.get(channel) ?? []), listener]);
    },
    removeListener: (channel: string, listener: Listener): void => {
      this.listeners.set(
        channel,
        (this.listeners.get(channel) ?? []).filter((kept) => kept !== listener),
      );
    },
    invoke: (channel: string, ...args: unknown[]): Promise<unknown> =>
      new Promise((resolve) => {
        this.invocations.push({ channel, args, resolve });
      }),
  };

  readonly contextBridge = {
    exposeInMainWorld: (name: string, api: unknown): void => {
      this.exposed = { name, api };
    },
  };

  push(channel: string, payload: unknown): void {
    for (const listener of this.listeners.get(channel) ?? []) {
      listener({}, payload);
    }
  }

  get channels(): string[] {
    return [...new Set([...this.listeners.keys(), ...this.invocations.map((made) => made.channel)])].sort();
  }
}

function isShellApi(value: unknown): value is ShellApi {
  return (
    typeof value === "object" &&
    value !== null &&
    ["invoke", "onProgress", "onServerState"].every((name) => name in value)
  );
}

function loadPreload(): { electron: FakeElectron; api: ShellApi } {
  const electron = new FakeElectron();
  const stand = new Module(ELECTRON);
  stand.exports = electron;
  stand.loaded = true;
  require.cache[ELECTRON] = stand;
  delete require.cache[PRELOAD];
  try {
    require(PRELOAD);
  } finally {
    delete require.cache[ELECTRON];
  }
  assert.equal(electron.exposed?.name, "belljar");
  const api = electron.exposed.api;
  assert.ok(isShellApi(api));
  return { electron, api };
}

function stamped(sequence: number, status: ServerStatus): StampedStatus {
  return { sequence, status };
}

async function settled(): Promise<void> {
  await new Promise((resolve) => setImmediate(resolve));
}

function snapshot(electron: FakeElectron): Deferred {
  const asked = electron.invocations.find((made) => made.channel === CHANNELS.serverState);
  assert.ok(asked !== undefined);
  return asked;
}

test("the preload exposes the three functions and nothing else", () => {
  const { api } = loadPreload();

  assert.deepEqual(Object.keys(api).sort(), ["invoke", "onProgress", "onServerState"]);
});

test("the preload speaks on the channels the main process listens on", () => {
  const { electron, api } = loadPreload();

  void api.invoke("ping");
  api.onProgress(() => undefined);
  api.onServerState(() => undefined);

  assert.deepEqual(electron.channels, Object.values(CHANNELS).sort());
});

test("invoke passes the method and its named params to the main process", () => {
  const { electron, api } = loadPreload();

  void api.invoke("models.fetch", { only: "missing" });

  assert.deepEqual(
    electron.invocations.map((made) => [made.channel, made.args]),
    [[CHANNELS.invoke, ["models.fetch", { only: "missing" }]]],
  );
});

test("a subscriber is first told the state at the time of subscribing, then each state after it", async () => {
  const { electron, api } = loadPreload();
  const seen: ServerStatus[] = [];

  api.onServerState((status) => seen.push(status));
  snapshot(electron).resolve(stamped(1, "starting"));
  await settled();
  electron.push(CHANNELS.serverState, stamped(2, "ready"));
  electron.push(CHANNELS.serverState, stamped(3, "restarting"));

  assert.deepEqual(seen, ["starting", "ready", "restarting"]);
});

test("a state pushed before the older one asked for comes back is not overwritten by it", async () => {
  const { electron, api } = loadPreload();
  const seen: ServerStatus[] = [];

  api.onServerState((status) => seen.push(status));
  electron.push(CHANNELS.serverState, stamped(2, "ready"));
  snapshot(electron).resolve(stamped(1, "starting"));
  await settled();

  assert.deepEqual(seen, ["ready"]);
});

test("the state asked for is not told twice when it was pushed as well", async () => {
  const { electron, api } = loadPreload();
  const seen: ServerStatus[] = [];

  api.onServerState((status) => seen.push(status));
  electron.push(CHANNELS.serverState, stamped(4, "failed"));
  snapshot(electron).resolve(stamped(4, "failed"));
  await settled();

  assert.deepEqual(seen, ["failed"]);
});

test("no state reaches a listener that has unsubscribed, not even the one asked for earlier", async () => {
  const { electron, api } = loadPreload();
  const seen: ServerStatus[] = [];

  const unsubscribe = api.onServerState((status) => seen.push(status));
  const held = electron.listeners.get(CHANNELS.serverState) ?? [];
  unsubscribe();
  snapshot(electron).resolve(stamped(1, "starting"));
  await settled();
  for (const listener of held) {
    listener({}, stamped(2, "ready"));
  }

  assert.deepEqual(seen, []);
  assert.deepEqual(electron.listeners.get(CHANNELS.serverState), []);
});

test("progress reaches a listener until it unsubscribes", () => {
  const { electron, api } = loadPreload();
  const seen: Progress[] = [];
  const progress: Progress = {
    id: 3,
    method: "models.fetch",
    current: 1,
    total: 2,
    message: "",
    section: null,
    etaSeconds: null,
    started: false,
  };

  const unsubscribe = api.onProgress((told) => seen.push(told));
  const held = electron.listeners.get(CHANNELS.progress) ?? [];
  electron.push(CHANNELS.progress, progress);
  unsubscribe();
  for (const listener of held) {
    listener({}, progress);
  }

  assert.deepEqual(seen, [progress]);
  assert.deepEqual(electron.listeners.get(CHANNELS.progress), []);
});
