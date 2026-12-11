// The settings of the Setup screen as they are saved, on the real server and against a shell
// whose answers the test holds back.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { after, before, test } from "node:test";

import type { InvokeOutcome, ShellApi } from "../api.mjs";
import { NOT_SAVED, isChanged, parseDefaults } from "../renderer/defaults-model.mjs";
import { createSettingsStore } from "../renderer/stores/settings-store.mjs";
import { realShell, type RealShell } from "./real-shell.mjs";

const TILE = "detection.tile_size";
const THREADS = "align.torch_threads";
let served: RealShell;

before(async () => {
  served = await realShell();
  await served.ready();
});

after(async () => {
  await served.close();
});

test("two changes of one field made without waiting end at the second, on the server and in the window", async () => {
  const store = createSettingsStore(served.api).getState;
  assert.equal(await store().load(), true);

  const first = store().hold(TILE, 512);
  const second = store().hold(TILE, 640);

  assert.deepEqual([await first, await second], [{ kind: "saved" }, { kind: "saved" }]);
  const kept = await served.api.invoke("settings.get");
  assert.ok(kept.ok);
  assert.equal(parseDefaults(kept.result)?.values[TILE], 640);
  assert.deepEqual(parseDefaults(kept.result)?.kept, [], "back at its default, the field follows it again");
  assert.equal(store().defaults?.values[TILE], 640);
  assert.equal(isChanged(store().defaults ?? { problem: null, values: {}, defaults: {}, kept: [TILE] }, TILE), false);
});

test("a change and the reset of its field made without waiting leave the field at its default", async () => {
  const store = createSettingsStore(served.api).getState;
  await store().load();

  const set = store().hold(TILE, 512);
  const reset = store().hold(TILE, "default");
  const again = store().hold(TILE, "default");

  assert.deepEqual([await set, await reset, await again], [{ kind: "saved" }, { kind: "saved" }, { kind: "unchanged" }]);
  assert.deepEqual(store().defaults?.kept, []);
});

test("a value the server refuses is told in its words, and the change after it is saved", async () => {
  const store = createSettingsStore(served.api).getState;
  await store().load();

  const refused = store().hold(THREADS, 0);
  const saved = store().hold(TILE, 512);

  assert.deepEqual(await refused, { kind: "failed", problem: "Input should be greater than or equal to 1" });
  assert.deepEqual(await saved, { kind: "saved" });
  assert.deepEqual([store().defaults?.values[THREADS], store().defaults?.values[TILE]], [4, 512]);
  assert.deepEqual(await store().hold(TILE, "default"), { kind: "saved" });
});

test("a damaged settings file is told as a problem, which a change ends", async () => {
  const damaged = await realShell({
    prepare: async (home) => {
      await mkdir(join(home, ".belljar"));
      await writeFile(join(home, ".belljar", "settings.json"), "{not json");
    },
  });
  try {
    await damaged.ready();
    const store = createSettingsStore(damaged.api).getState;
    await store().load();
    const problem = store().defaults?.problem;

    assert.deepEqual(await store().hold(TILE, 512), { kind: "saved" });

    assert.equal(problem, "The saved settings were damaged. The defaults are in use.");
    assert.equal(store().defaults?.problem, null);
  } finally {
    await damaged.close();
  }
});

const DEFAULTS = { detection: { confidence_threshold: 0.5, tile_size: 640 }, align: { torch_threads: 4, fetch_weights: true } };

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
      onLog: () => () => undefined,
    },
    async answer(instead) {
      // A request reaches the shell some turns after the answer to the one before it.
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
