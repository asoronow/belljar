import assert from "node:assert/strict";
import { createRequire, Module } from "node:module";
import { join } from "node:path";

import type { WindowApi } from "../api.mjs";

const require = createRequire(import.meta.url);
const PRELOAD = join(import.meta.dirname, "..", "preload", "preload.cjs");
const ELECTRON = require.resolve("electron");

type Listener = (event: object, payload: unknown) => void;

/** An invocation of the preload that waits for the test to answer it. */
export interface Deferred {
  readonly channel: string;
  readonly args: readonly unknown[];
  resolve(value: unknown): void;
}

/** The two modules of electron the preload uses, recording what it does with them. */
export class FakeElectron {
  readonly listeners = new Map<string, Listener[]>();
  readonly invocations: Deferred[] = [];
  /** What the preload sent without asking for an answer. */
  readonly sent: { readonly channel: string; readonly args: readonly unknown[] }[] = [];
  exposed: { readonly name: string; readonly api: unknown } | null = null;
  /** Given, it answers what the preload invokes, as the main process would. */
  main: ((channel: string, args: readonly unknown[]) => Promise<unknown>) | null = null;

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
    send: (channel: string, ...args: unknown[]): void => {
      this.sent.push({ channel, args });
    },
    invoke: (channel: string, ...args: unknown[]): Promise<unknown> =>
      this.main?.(channel, args) ??
      new Promise((resolve) => {
        this.invocations.push({ channel, args, resolve });
      }),
  };

  readonly contextBridge = {
    exposeInMainWorld: (name: string, api: unknown): void => {
      this.exposed = { name, api };
    },
  };

  /** Deliver a payload to every listener of a channel, as the main process sends one. */
  push(channel: string, payload: unknown): void {
    for (const listener of this.listeners.get(channel) ?? []) {
      listener({}, payload);
    }
  }

  /** Every channel the preload listened on, invoked or sent to, sorted. */
  get channels(): string[] {
    return [...new Set([...this.listeners.keys(), ...this.invocations.map((made) => made.channel), ...this.sent.map((made) => made.channel)])].sort();
  }
}

function isWindowApi(value: unknown): value is WindowApi {
  return typeof value === "object" && value !== null && ["invoke", "run", "onServerState", "onLog", "console"].every((name) => name in value);
}

/** Run the preload as built, against a stand-in for electron, and take what it exposes to the window. */
export function loadPreload(): { electron: FakeElectron; api: WindowApi } {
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
  assert.ok(isWindowApi(api));
  return { electron, api };
}
