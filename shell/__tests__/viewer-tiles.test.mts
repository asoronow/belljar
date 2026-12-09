import assert from "node:assert/strict";
import { test } from "node:test";

import { RETRY_DELAYS_MS, createLayerLoads, loadTile } from "../renderer/viewer-tiles.mjs";

interface Held {
  readonly url: string;
  cancelled: boolean;
  finish(): void;
  fail(): void;
}

/** A tile whose images load when the test says so, and whose waits are over at once. */
function tile(channels: readonly number[], retryDelaysMs?: readonly number[]): {
  readonly loads: Held[];
  readonly waits: number[];
  readonly outcome: Promise<readonly string[] | "refused">;
  cancel(): void;
} {
  const loads: Held[] = [];
  const waits: number[] = [];
  const loading = loadTile<string>({
    urls: (attempt) => channels.map((channel) => `${String(channel)}/0/0_0.png?v=1${attempt > 0 ? `.${String(attempt)}` : ""}`),
    load(url) {
      let finish: () => void = () => undefined;
      let fail: () => void = () => undefined;
      const done = new Promise<string>((resolve, reject) => {
        finish = () => {
          resolve(`image of ${url}`);
        };
        fail = () => {
          reject(new Error("not loaded"));
        };
      });
      const held: Held = { url, cancelled: false, finish, fail };
      loads.push(held);
      return {
        done,
        cancel() {
          held.cancelled = true;
          fail();
        },
      };
    },
    wait(ms) {
      waits.push(ms);
      return { done: Promise.resolve(), cancel: () => undefined };
    },
    ...(retryDelaysMs === undefined ? {} : { retryDelaysMs }),
  });
  return {
    loads,
    waits,
    outcome: loading.done.catch(() => "refused" as const),
    cancel: () => {
      loading.cancel();
    },
  };
}

function turn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

test("the images of a tile load together and are answered in the order of its channels", async () => {
  const made = tile([0, 2, 5]);

  assert.deepEqual(made.loads.map((load) => load.url), ["0/0/0_0.png?v=1", "2/0/0_0.png?v=1", "5/0/0_0.png?v=1"]);
  for (const load of [...made.loads].reverse()) {
    load.finish();
  }

  assert.deepEqual(await made.outcome, ["image of 0/0/0_0.png?v=1", "image of 2/0/0_0.png?v=1", "image of 5/0/0_0.png?v=1"]);
  assert.deepEqual(made.waits, []);
});

test("a tile with no channel shown has no image to wait for", async () => {
  const made = tile([]);

  assert.deepEqual(await made.outcome, []);
  assert.deepEqual(made.loads, []);
});

test("a tile gone while its section is replaced is tried again, whole, and shown once it is back", async () => {
  const made = tile([0, 1]);
  made.loads[0]?.finish();
  made.loads[1]?.fail();
  await turn();

  assert.deepEqual(made.waits, [RETRY_DELAYS_MS[0]]);
  assert.deepEqual(made.loads.slice(2).map((load) => load.url), ["0/0/0_0.png?v=1.1", "1/0/0_0.png?v=1.1"], "under an address of its own, so no kept answer is shown");
  made.loads[2]?.fail();
  await turn();
  assert.equal(made.loads[3]?.cancelled, true, "the image of the other channel is given up with it");
  made.loads[4]?.finish();
  made.loads[5]?.finish();

  assert.deepEqual(await made.outcome, ["image of 0/0/0_0.png?v=1.2", "image of 1/0/0_0.png?v=1.2"], "both of the same try");
  assert.deepEqual(made.waits, RETRY_DELAYS_MS.slice(0, 2));
});

test("a tile that stays gone is given up after its tries", async () => {
  const made = tile([0]);
  for (let attempt = 0; attempt <= RETRY_DELAYS_MS.length; attempt++) {
    made.loads[attempt]?.fail();
    await turn();
  }

  assert.equal(await made.outcome, "refused");
  assert.equal(made.loads.length, RETRY_DELAYS_MS.length + 1);
  assert.deepEqual(made.waits, RETRY_DELAYS_MS);
});

test("with no further try a tile is given up at once", async () => {
  const made = tile([0], []);
  made.loads[0]?.fail();

  assert.equal(await made.outcome, "refused");
  assert.deepEqual(made.waits, []);
});

test("a tile that is not wanted any more stops loading and is not tried again", async () => {
  const made = tile([0, 1]);
  made.loads[0]?.finish();

  made.cancel();

  assert.equal(await made.outcome, "refused");
  assert.deepEqual(made.loads.map((load) => load.cancelled), [true, true]);
  await turn();
  assert.equal(made.loads.length, 2);
});

test("a tile given up while it waits for another try is not tried", async () => {
  let release: () => void = () => undefined;
  const loads: string[] = [];
  const loading = loadTile<string>({
    urls: (attempt) => [`0/0/0_0.png?${String(attempt)}`],
    load(url) {
      loads.push(url);
      return { done: Promise.reject(new Error("not loaded")), cancel: () => undefined };
    },
    wait: () => ({
      done: new Promise<void>((resolve) => {
        release = resolve;
      }),
      cancel() {
        release();
      },
    }),
  });
  const outcome = loading.done.catch(() => "refused");
  await turn();

  loading.cancel();

  assert.equal(await outcome, "refused");
  assert.deepEqual(loads, ["0/0/0_0.png?0"]);
});

test("a tile given up while it waits on the clock is refused without the wait running out", async () => {
  const loading = loadTile<string>({
    urls: () => ["0/0/0_0.png"],
    load: () => ({ done: Promise.reject(new Error("not loaded")), cancel: () => undefined }),
    retryDelaysMs: [60_000],
  });
  const outcome = loading.done.catch(() => "refused");
  await turn();
  const before = Date.now();

  loading.cancel();

  assert.equal(await outcome, "refused");
  assert.ok(Date.now() - before < 1000, "the timer is cleared, or the test would still be waiting on it");
});

test("a layer counts the loads under way and the tiles that could not be had", () => {
  let changes = 0;
  const layer = createLayerLoads(() => {
    changes += 1;
  });

  const first = layer.begin(() => undefined);
  const second = layer.begin(() => undefined);
  assert.equal(layer.loading, 2);
  assert.equal(first(), true);
  assert.equal(second("0/0_0"), true);
  assert.equal(second("0/0_0"), false, "a load ends once");

  assert.deepEqual([layer.loading, layer.missing, changes], [0, 1, 4]);
});

test("dropping a layer stops its loads, and what they come to afterwards counts for nothing", () => {
  const stopped: string[] = [];
  const layer = createLayerLoads(() => undefined);
  const ended = layer.begin(() => undefined);
  ended("1/0_0");
  const running = layer.begin(() => {
    stopped.push("running");
  });

  layer.drop();
  layer.drop();

  assert.deepEqual(stopped, ["running"]);
  assert.equal(layer.dropped, true);
  assert.equal(running("2/0_0"), false, "the failure of a stopped load is not a missing tile");
  assert.equal(layer.begin(() => stopped.push("late"))("3/0_0"), false, "a load that starts late is not counted");
  assert.deepEqual([layer.loading, layer.missing], [0, 0]);
  assert.deepEqual(stopped, ["running"]);
});
