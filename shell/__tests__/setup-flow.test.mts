// The Setup methods through the bridge and the client, against the stand-in server.
import assert from "node:assert/strict";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import type { Progress } from "./flow-bridge.mjs";
import { flowBridge, type FlowBridge as Bridge } from "./flow-bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { atlasRows, atlasesAfter, INITIAL_ATLASES, parseAgeRanges } from "../renderer/atlases-model.mjs";
import { isChanged, parseDefaults, refusalFor, resetParams, setParams } from "../renderer/defaults-model.mjs";
import { isSuperseded } from "../renderer/section-model.mjs";
import { fetchSucceeded } from "../renderer/setup-model.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const clients: RpcClient[] = [];

function shell(env: Record<string, string> = {}): { bridge: Bridge; client: RpcClient; progress: Progress[] } {
  const client = new RpcClient({ command: process.execPath, args: [FAKE_SERVER], env: { ...process.env, ...env } });
  clients.push(client);
  const progress: Progress[] = [];
  const bridge = flowBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => undefined,
    chooseFolder: () => Promise.resolve(null),
    readTileMeta: () => Promise.resolve({ tiles: "none" as const }),
  });
  bridge.on("progress", (told) => progress.push(told));
  client.start();
  return { bridge, client, progress };
}

afterEach(async () => {
  for (const made of clients.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

test("the status of the atlas tells every age range, and a fetch for one makes it ready", async () => {
  const { bridge, progress } = shell({ FAKE_SERVER_ATLASES: "p28_55", FAKE_SERVER_ATLAS_PROGRESS: "1" });

  const status = await bridge("atlas.status", undefined);
  assert.ok(status.ok);
  assert.deepEqual(parseAgeRanges(status.result), { adult: true, p28_55: true, p18_27: false, p11_17: false, p7_10: false, p4_6: false });

  const fetched = await bridge("atlas.fetch", { age_range: "p4_6" });
  assert.ok(fetched.ok);
  assert.equal(fetchSucceeded(fetched.result), true);
  assert.equal(parseAgeRanges(fetched.result)?.p4_6, true);
  const [start, ...reports] = progress;
  assert.deepEqual([start?.method, start?.current, start?.total], ["atlas.fetch", 0, 0]);
  assert.ok(reports.length > 0 && reports.every((told) => told.method === "atlas.fetch" && told.total === 100));
});

test("an atlas whose download fails answers without success, and its row offers another try", async () => {
  const { bridge } = shell({ FAKE_SERVER_ATLAS_FAILS: "p7_10" });
  const status = await bridge("atlas.status", undefined);
  assert.ok(status.ok);
  const onDisk = parseAgeRanges(status.result);
  assert.ok(onDisk !== null);

  const fetched = await bridge("atlas.fetch", { age_range: "p7_10" });

  assert.ok(fetched.ok);
  assert.equal(fetchSucceeded(fetched.result), false);
  const state = [
    { type: "status", onDisk } as const,
    { type: "ask", range: "p7_10" } as const,
    { type: "started", range: "p7_10" } as const,
    { type: "ended", range: "p7_10", end: "failed" } as const,
  ].reduce(atlasesAfter, INITIAL_ATLASES);
  assert.equal(atlasRows(state, { serverReady: true, adult: "idle" }).find((row) => row.range === "p7_10")?.action?.label, "Try again");
});

test("a download of an atlas the window stops is answered as cancelled and leaves it missing", async () => {
  const { bridge } = shell({ FAKE_SERVER_FETCH_STEP_MS: "50", FAKE_SERVER_ATLAS_PROGRESS: "1" });
  const first = new Promise<void>((resolve) => {
    bridge.once("progress", () => {
      resolve();
    });
  });

  const fetching = bridge("atlas.fetch", { age_range: "p11_17" });
  await first;
  assert.deepEqual(await bridge("shell.cancel", { method: "atlas.fetch" }), { ok: true, result: { cancelled: 1 } });

  assert.equal(isSuperseded(await fetching), true);
  const status = await bridge("atlas.status", undefined);
  assert.equal(status.ok && parseAgeRanges(status.result)?.p11_17, false);
});

test("a setting is changed, told as changed, and reset to its default", async () => {
  const { bridge } = shell();
  const read = async (): Promise<NonNullable<ReturnType<typeof parseDefaults>>> => {
    const outcome = await bridge("settings.get", undefined);
    assert.ok(outcome.ok);
    const defaults = parseDefaults(outcome.result);
    assert.ok(defaults !== null);
    return defaults;
  };

  assert.equal((await read()).problem, null, "no file yet is no problem");
  const set = await bridge("settings.set", setParams("detection.tile_size", 512));
  assert.ok(set.ok);
  let defaults = await read();
  assert.deepEqual(parseDefaults(set.result), defaults, "a change is answered with the settings as they then are");
  assert.equal(defaults.values["detection.tile_size"], 512);
  assert.equal(isChanged(defaults, "detection.tile_size"), true);

  const reset = await bridge("settings.reset", resetParams("detection.tile_size"));
  assert.ok(reset.ok);
  defaults = await read();
  assert.deepEqual(parseDefaults(reset.result), defaults);
  assert.equal(defaults.values["detection.tile_size"], 640);
  assert.equal(isChanged(defaults, "detection.tile_size"), false);
});

test("a value the server refuses changes nothing and is told by the field it names", async () => {
  const { bridge } = shell({ FAKE_SERVER_SETTINGS_REFUSE: "detection.tile_size" });

  const outcome = await bridge("settings.set", setParams("detection.tile_size", 513));

  assert.ok(!outcome.ok);
  assert.equal(outcome.error.code, -32602);
  assert.equal(refusalFor(outcome.error.message, "detection.tile_size"), "Value error, this machine cannot use that value");
  const after = await bridge("settings.get", undefined);
  assert.equal(after.ok && parseDefaults(after.result)?.values["detection.tile_size"], 640);
});

test("a settings file with a problem is told until a change writes a new one", async () => {
  const { bridge } = shell({ FAKE_SERVER_SETTINGS_STATUS: "malformed" });

  const outcome = await bridge("settings.get", undefined);
  assert.ok(outcome.ok);
  assert.equal(parseDefaults(outcome.result)?.problem, "The saved settings were damaged. The defaults are in use.");

  const set = await bridge("settings.set", setParams("detection.tile_size", 512));
  assert.ok(set.ok);
  assert.equal(parseDefaults(set.result)?.problem, null);
  const after = await bridge("settings.get", undefined);
  assert.equal(after.ok && parseDefaults(after.result)?.problem, null);
});

test("a server that keeps no settings answers that it has no such method", async () => {
  const { bridge } = shell({ FAKE_SERVER_SETTINGS: "none" });

  const outcome = await bridge("settings.get", undefined);

  assert.equal(!outcome.ok && outcome.error.code, -32601);
});
