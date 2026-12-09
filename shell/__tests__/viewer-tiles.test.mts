import assert from "node:assert/strict";
import { test } from "node:test";

import { LruCache, TileStore } from "../renderer/viewer-tiles.mjs";

interface Held {
  readonly key: string;
  readonly attempt: number;
  cancelled: boolean;
  finish(image: string): void;
  fail(): void;
}

/** A store whose loads are answered when the test says so, and whose waits are over at once. */
function store(options: { limit?: number; slack?: number; concurrent?: number; retryDelaysMs?: readonly number[] } = {}): {
  readonly tiles: TileStore<string>;
  readonly loads: Held[];
  readonly waits: number[];
  settled: number;
} {
  const made = {
    loads: [] as Held[],
    waits: [] as number[],
    settled: 0,
    tiles: new TileStore<string>({
      ...options,
      load(key, attempt) {
        let finish: (image: string) => void = () => undefined;
        let fail: () => void = () => undefined;
        const done = new Promise<string>((resolve, reject) => {
          finish = resolve;
          fail = () => {
            reject(new Error("not loaded"));
          };
        });
        const held: Held = { key, attempt, cancelled: false, finish, fail };
        made.loads.push(held);
        return {
          done,
          cancel() {
            held.cancelled = true;
            fail();
          },
        };
      },
      settled() {
        made.settled += 1;
      },
      wait(ms) {
        made.waits.push(ms);
        return Promise.resolve();
      },
    }),
  };
  return made;
}

function turn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

test("the cache keeps the most recently used and drops the oldest past its limit", () => {
  const cache = new LruCache<number>(2);

  assert.deepEqual(cache.set("a", 1), []);
  assert.deepEqual(cache.set("b", 2), []);
  assert.equal(cache.get("a"), 1);
  assert.deepEqual(cache.set("c", 3), ["b"]);
  assert.equal(cache.has("b"), false);
  assert.equal(cache.get("b"), undefined);
  assert.deepEqual(cache.set("a", 4), []);
  assert.equal(cache.get("a"), 4);
  assert.equal(cache.size, 2);
  cache.clear();
  assert.equal(cache.size, 0);
  assert.deepEqual(new LruCache<number>(0).set("a", 1), []);
});

test("wanted tiles load a few at a time, in the order they are wanted", async () => {
  const made = store({ concurrent: 2 });

  made.tiles.want(["a", "b", "c"]);
  assert.deepEqual(made.loads.map((load) => load.key), ["a", "b"]);
  assert.equal(made.tiles.state("c"), "loading");
  made.loads[0]?.finish("image a");
  await turn();

  assert.equal(made.tiles.get("a"), "image a");
  assert.equal(made.tiles.state("a"), "loaded");
  assert.deepEqual(made.loads.map((load) => load.key), ["a", "b", "c"]);
  assert.equal(made.settled, 1);
  assert.equal(made.tiles.loading, 2);
});

test("a tile that is not wanted any more is dropped from the queue and its load cancelled", async () => {
  const made = store({ concurrent: 1 });

  made.tiles.want(["a", "b"]);
  made.tiles.want(["c"]);
  await turn();

  assert.equal(made.loads[0]?.cancelled, true);
  assert.deepEqual(made.loads.map((load) => load.key), ["a", "c"]);
  assert.equal(made.tiles.state("a"), "absent");
  assert.equal(made.tiles.state("b"), "absent");
  assert.equal(made.settled, 0);
  made.loads[1]?.finish("image c");
  await turn();
  assert.equal(made.tiles.get("c"), "image c");
});

test("a tile that is held or on its way is not loaded again", async () => {
  const made = store();

  made.tiles.want(["a"]);
  made.tiles.want(["a", "b"]);
  made.loads[0]?.finish("image a");
  await turn();
  made.tiles.want(["a", "b"]);

  assert.deepEqual(made.loads.map((load) => load.key), ["a", "b"]);
});

test("a tile that does not load is tried again before it is given up as missing", async () => {
  const made = store({ retryDelaysMs: [10, 20] });

  made.tiles.want(["a"]);
  made.loads[0]?.fail();
  await turn();
  assert.equal(made.tiles.state("a"), "loading");
  made.loads[1]?.fail();
  await turn();
  made.loads[2]?.fail();
  await turn();

  assert.deepEqual(made.loads.map((load) => load.attempt), [0, 1, 2]);
  assert.deepEqual(made.waits, [10, 20]);
  assert.equal(made.tiles.state("a"), "missing");
  assert.equal(made.tiles.get("a"), undefined);
  assert.equal(made.settled, 1);
  made.tiles.want(["a"]);
  assert.equal(made.loads.length, 3, "a tile given up is not asked for again");
});

test("a tile that loads on a later try is shown", async () => {
  const made = store({ retryDelaysMs: [10, 20] });

  made.tiles.want(["a"]);
  made.loads[0]?.fail();
  await turn();
  made.loads[1]?.finish("image a");
  await turn();

  assert.equal(made.tiles.state("a"), "loaded");
  assert.deepEqual(made.waits, [10]);
});

test("a tile that stopped being wanted while it waited for another try is not tried", async () => {
  const made = store({ retryDelaysMs: [10] });

  made.tiles.want(["a"]);
  made.loads[0]?.fail();
  made.tiles.want([]);
  await turn();

  assert.equal(made.loads.length, 1);
  assert.equal(made.tiles.state("a"), "absent");
});

test("clearing forgets the tiles held, given up and on their way", async () => {
  const made = store({ retryDelaysMs: [] });

  made.tiles.want(["a", "b", "c"]);
  made.loads[0]?.finish("image a");
  made.loads[1]?.fail();
  await turn();
  assert.equal(made.tiles.state("b"), "missing");
  made.tiles.clear();
  made.loads[2]?.finish("late");
  await turn();

  assert.equal(made.loads[2]?.cancelled, true);
  for (const key of ["a", "b", "c"]) {
    assert.equal(made.tiles.state(key), "absent");
  }
  made.tiles.want(["b"]);
  assert.equal(made.loads.at(-1)?.key, "b", "a tile given up before is asked for again");
});

test("past its limit the store drops the tiles used longest ago", async () => {
  const made = store({ limit: 2, slack: 0 });

  for (const key of ["a", "b", "c"]) {
    made.tiles.want([key]);
    made.loads.at(-1)?.finish(`image ${key}`);
    await turn();
  }

  assert.equal(made.tiles.state("a"), "absent");
  assert.equal(made.tiles.get("b"), "image b");
  assert.equal(made.tiles.get("c"), "image c");
});

test("the cache never drops a key that is held, and keeps to a limit raised for once", () => {
  const cache = new LruCache<number>(2);
  cache.set("a", 1);
  cache.set("b", 2);

  assert.deepEqual(cache.set("c", 3, (key) => key === "a"), ["b"]);
  assert.deepEqual(cache.set("d", 4, () => true), []);
  assert.equal(cache.size, 3);
  assert.deepEqual(cache.set("e", 5, () => false, 4), []);
  assert.deepEqual(cache.set("f", 6, () => false, 1), ["a", "c", "d"], "a limit below its own is not kept to");
  assert.deepEqual(cache.set("g", 7), ["e"]);
});

test("a wanted set larger than the limit settles, and nothing of it is loaded again", async () => {
  const made = store({ limit: 4, slack: 0, concurrent: 3 });
  const keys = Array.from({ length: 10 }, (_key, index) => `tile ${String(index)}`);

  for (let round = 0; round < 6; round++) {
    made.tiles.want(keys);
    for (const load of made.loads) {
      load.finish(`image ${load.key}`);
    }
    await turn();
  }

  assert.deepEqual(made.loads.map((load) => load.key), keys, "each tile was loaded once");
  assert.equal(made.tiles.loading, 0);
  for (const key of keys) {
    assert.equal(made.tiles.state(key), "loaded", key);
  }
  made.tiles.want(keys);
  assert.equal(made.loads.length, keys.length, "wanting them again loads nothing");
});

test("tiles that stopped being wanted are dropped down to the limit, and some slack past the wanted", async () => {
  const made = store({ limit: 2, slack: 1 });
  const first = ["a", "b", "c", "d"];
  made.tiles.want(first);
  for (const load of made.loads) {
    load.finish(`image ${load.key}`);
  }
  await turn();

  made.tiles.want(["e", "f"]);
  for (const load of made.loads.slice(first.length)) {
    load.finish(`image ${load.key}`);
  }
  await turn();

  assert.deepEqual(
    [...first, "e", "f"].map((key) => made.tiles.state(key)),
    ["absent", "absent", "absent", "loaded", "loaded", "loaded"],
  );
});
