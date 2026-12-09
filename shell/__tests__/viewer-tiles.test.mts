import assert from "node:assert/strict";
import { test } from "node:test";

import { RETRY_DELAYS_MS, loadTile } from "../renderer/viewer-tiles.mjs";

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
      return Promise.resolve();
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
    wait: () =>
      new Promise<void>((resolve) => {
        release = resolve;
      }),
  });
  const outcome = loading.done.catch(() => "refused");
  await turn();

  loading.cancel();
  release();

  assert.equal(await outcome, "refused");
  assert.deepEqual(loads, ["0/0/0_0.png?0"]);
});
