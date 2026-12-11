// The settings of the Setup screen as they are saved, against the stand-in server and against
// a shell whose answers the test holds back.
import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import type { InvokeOutcome, ShellApi } from "../api.mjs";
import { NOT_SAVED, isChanged, parseDefaults } from "../renderer/defaults-model.mjs";
import { createSettingsStore } from "../renderer/stores/settings-store.mjs";
import { harness, watcher, type Harness } from "./setup-harness.mjs";

const TILE = "detection.tile_size";
const open: Harness[] = [];

afterEach(async () => {
  for (const made of open.splice(0)) {
    await made.close();
  }
});

async function served(env: Record<string, string> = {}): Promise<Harness> {
  const made = harness(env);
  open.push(made);
  const watch = watcher();
  made.client.on("status", () => {
    watch.changed();
  });
  made.client.start();
  await watch.until(() => made.client.status === "ready", "the server");
  return made;
}

test("two changes of one field made without waiting end at the second, on the server and in the window", async () => {
  const { shell } = await served();
  const store = createSettingsStore(shell).getState;
  assert.equal(await store().load(), true);

  const first = store().hold(TILE, 512);
  const second = store().hold(TILE, 640);

  assert.deepEqual([await first, await second], [{ kind: "saved" }, { kind: "saved" }]);
  const kept = await shell.invoke("settings.get");
  assert.ok(kept.ok);
  assert.equal(parseDefaults(kept.result)?.values[TILE], 640);
  assert.deepEqual(parseDefaults(kept.result)?.kept, [], "back at its default, the field follows it again");
  assert.equal(store().defaults?.values[TILE], 640);
  assert.equal(isChanged(store().defaults ?? { problem: null, values: {}, defaults: {}, kept: [TILE] }, TILE), false);
});

test("a change and the reset of its field made without waiting leave the field at its default", async () => {
  const { shell } = await served();
  const store = createSettingsStore(shell).getState;
  await store().load();

  const set = store().hold(TILE, 512);
  const reset = store().hold(TILE, "default");
  const again = store().hold(TILE, "default");

  assert.deepEqual([await set, await reset, await again], [{ kind: "saved" }, { kind: "saved" }, { kind: "unchanged" }]);
  assert.deepEqual(store().defaults?.kept, []);
});

test("a value the server refuses is told in its words, and the change after it is saved", async () => {
  const { shell } = await served({ FAKE_SERVER_SETTINGS_REFUSE: TILE });
  const store = createSettingsStore(shell).getState;
  await store().load();

  const refused = store().hold(TILE, 700);
  const saved = store().hold("align.torch_threads", 2);

  assert.deepEqual(await refused, { kind: "failed", problem: "Value error, this machine cannot use that value" });
  assert.deepEqual(await saved, { kind: "saved" });
  assert.equal(store().defaults?.values[TILE], 640);
  assert.equal(store().defaults?.values["align.torch_threads"], 2);
});

test("a change made on a settings file with a problem ends the problem", async () => {
  const { shell } = await served({ FAKE_SERVER_SETTINGS_STATUS: "malformed" });
  const store = createSettingsStore(shell).getState;
  await store().load();
  assert.equal(store().defaults?.problem, "The saved settings were damaged. The defaults are in use.");

  assert.deepEqual(await store().hold(TILE, 512), { kind: "saved" });

  assert.equal(store().defaults?.problem, null);
});

const DEFAULTS = { detection: { confidence_threshold: 0.85, tile_size: 640 }, align: { torch_threads: 4, fetch_weights: true } };

/** A shell that keeps settings by itself and answers each request when the test lets it. */
function held(): { shell: ShellApi; asked: string[]; answer(with_?: InvokeOutcome | Error): Promise<void> } {
  const values: Record<string, Record<string, unknown>> = {};
  const asked: string[] = [];
  const pending: ((outcome: InvokeOutcome | Error | undefined) => void)[] = [];
  const settings = (): InvokeOutcome => ({ ok: true, result: { values: structuredClone(values), defaults: DEFAULTS, status: "ok", problem: null } });
  return {
    asked,
    shell: {
      invoke(method, params) {
        asked.push(method);
        return new Promise<InvokeOutcome>((resolve, reject) => {
          pending.push((instead) => {
            if (instead instanceof Error) {
              reject(instead);
            } else if (instead !== undefined) {
              resolve(instead);
            } else {
              if (method === "settings.set") {
                Object.assign(values, structuredClone(params?.["values"]));
              } else if (method === "settings.reset") {
                Reflect.deleteProperty(values, "detection");
              }
              resolve(settings());
            }
          });
        });
      },
      run: () => {
        throw new Error("the settings start no run");
      },
      onServerState: () => () => undefined,
    },
    async answer(instead) {
      // The request is made a turn after what was asked before it was answered.
      for (let turn = 0; turn < 20 && pending.length === 0; turn++) {
        await Promise.resolve();
      }
      const next = pending.shift();
      assert.ok(next !== undefined, "nothing was asked");
      next(instead);
    },
  };
}

test("a reading asked for during a change is made after it, and does not bring back the value from before", async () => {
  const { shell, asked, answer } = held();
  const store = createSettingsStore(shell).getState;
  const loaded = store().load();
  await answer();
  await loaded;

  const saved = store().hold(TILE, 512);
  const read = store().load();
  await answer();
  await answer();

  assert.deepEqual([await saved, await read], [{ kind: "saved" }, true]);
  assert.deepEqual(asked, ["settings.get", "settings.set", "settings.get"]);
  assert.equal(store().defaults?.values[TILE], 512);
});

test("a change whose request is rejected is not saved, and the changes after it are made all the same", async () => {
  const { shell, answer } = held();
  const store = createSettingsStore(shell).getState;
  const loaded = store().load();
  await answer();
  await loaded;

  const lost = store().hold(TILE, 512);
  const saved = store().hold(TILE, 256);
  await answer(new Error("the channel is closed"));
  await answer();

  assert.deepEqual([await lost, await saved], [{ kind: "failed", problem: NOT_SAVED }, { kind: "saved" }]);
  assert.equal(store().defaults?.values[TILE], 256);
});

test("a failure that is no refusal of the value is told as not saved, whatever its message", async () => {
  const { shell, answer } = held();
  const store = createSettingsStore(shell).getState;
  const loaded = store().load();
  await answer();
  await loaded;

  const failed = store().hold(TILE, 512);
  await answer({ ok: false, error: { kind: "failed", code: -32603, message: "detection.tile_size: The settings cannot be written ([Errno 28] No space left on device)" } });

  assert.deepEqual(await failed, { kind: "failed", problem: NOT_SAVED });
  assert.equal(store().defaults?.values[TILE], 640);
});
