import assert from "node:assert/strict";
import { test } from "node:test";

import { CHANNELS, type ServerStatus, type StampedStatus } from "../api.mjs";
import { loadPreload, type Deferred, type FakeElectron } from "./preload-harness.mjs";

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

test("the preload exposes the four functions and the console, and nothing else", () => {
  const { api } = loadPreload();

  assert.deepEqual(Object.keys(api).sort(), ["console", "invoke", "onLog", "onServerState", "run"]);
  assert.deepEqual(Object.keys(api.console).sort(), ["onData", "onExit", "resize", "restart", "start", "write"]);
});

test("the console sends what is typed and passes on what the shell writes, until unsubscribed", () => {
  const { electron, api } = loadPreload();
  const written: string[] = [];

  api.console.write("ls\r");
  const stop = api.console.onData((data) => written.push(data));
  electron.push(CHANNELS.consoleData, "file");
  stop();
  electron.push(CHANNELS.consoleData, "late");

  assert.deepEqual(electron.sent, [{ channel: CHANNELS.consoleWrite, args: ["ls\r"] }]);
  assert.deepEqual(written, ["file"]);
});

test("the preload speaks on the channels the main process listens on", () => {
  const { electron, api } = loadPreload();

  void api.invoke("ping");
  api.run("models.fetch").cancel();
  api.onServerState(() => undefined);
  api.onLog(() => undefined);
  const size = { cols: 80, rows: 24 };
  void api.console.start(size);
  void api.console.restart(size);
  api.console.write("");
  api.console.resize(size);
  api.console.onData(() => undefined);
  api.console.onExit(() => undefined);

  assert.deepEqual(electron.channels, Object.values(CHANNELS).sort());
});

test("invoke passes the method and its named params to the main process", () => {
  const { electron, api } = loadPreload();

  void api.invoke("project.status", { folder: "/data/brain" });

  assert.deepEqual(
    electron.invocations.map((made) => [made.channel, made.args]),
    [[CHANNELS.invoke, ["project.status", { folder: "/data/brain" }]]],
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
