import assert from "node:assert/strict";
import { test } from "node:test";

import { CHANNELS_LIMIT, SIDE_LIMIT, TILE_SIZES, levelsOf, metaOf, parsePyramid } from "../renderer/pyramid.mjs";
import { levelSizes, syntheticMeta } from "./synthetic-pyramid.mjs";

function meta(width: number, height: number, change: Record<string, unknown> = {}): Record<string, unknown> {
  const tileSize = typeof change["tile_size"] === "number" ? change["tile_size"] : 512;
  const channels = typeof change["channels"] === "number" ? Math.max(0, Math.floor(change["channels"])) : 1;
  return {
    version: 1,
    width,
    height,
    channels,
    tile_size: tileSize,
    levels: levelsOf({ width, height }, tileSize),
    display_range: Array.from({ length: channels }, () => [0, 255]),
    ...change,
  };
}

test("the levels of a section halve, rounding up, down to the first that fits one tile", () => {
  assert.deepEqual(levelsOf({ width: 3000, height: 2200 }, 512), [
    { width: 3000, height: 2200 },
    { width: 1500, height: 1100 },
    { width: 750, height: 550 },
    { width: 375, height: 275 },
  ]);
  assert.deepEqual(levelsOf({ width: 512, height: 512 }, 512), [{ width: 512, height: 512 }]);
  assert.deepEqual(levelsOf({ width: 513, height: 1 }, 512), [
    { width: 513, height: 1 },
    { width: 257, height: 1 },
  ]);
  assert.deepEqual(levelsOf({ width: 3000, height: 2200 }, 512), levelSizes(3000, 2200, 512), "as the made-up sections are written");
});

test("each bound of a pyramid is accepted at its edge and refused past it", () => {
  const [least, most] = TILE_SIZES;

  assert.notEqual(parsePyramid(meta(SIDE_LIMIT, 1)), null);
  assert.equal(parsePyramid(meta(SIDE_LIMIT + 1, 1)), null);
  assert.notEqual(parsePyramid(meta(1, SIDE_LIMIT)), null);
  assert.equal(parsePyramid(meta(1, SIDE_LIMIT + 1)), null);
  assert.equal(parsePyramid(meta(0, 10)), null);
  assert.equal(parsePyramid(meta(10, 0)), null);
  assert.notEqual(parsePyramid(meta(10, 10, { channels: CHANNELS_LIMIT })), null);
  assert.equal(parsePyramid(meta(10, 10, { channels: CHANNELS_LIMIT + 1 })), null);
  assert.equal(parsePyramid(meta(10, 10, { channels: 0 })), null);
  assert.notEqual(parsePyramid(meta(1000, 1000, { tile_size: least })), null);
  assert.equal(parsePyramid(meta(1000, 1000, { tile_size: least - 1 })), null);
  assert.notEqual(parsePyramid(meta(10_000, 10_000, { tile_size: most })), null);
  assert.equal(parsePyramid(meta(10_000, 10_000, { tile_size: most + 1 })), null);
});

for (const [name, change] of [
  ["a width that is no whole number", { width: 1100.5 }],
  ["a width that is text", { width: "1100" }],
  ["channels that are no whole number", { channels: 1.5 }],
  ["a tile size that is no number", { tile_size: null }],
  ["no levels", { levels: [] }],
  ["levels that are no list", { levels: { width: 1100, height: 600 } }],
  ["a first level that is not the full size", { levels: [{ width: 550, height: 300 }, { width: 275, height: 150 }] }],
  ["a level that is not half the one before", { levels: [{ width: 1100, height: 600 }, { width: 500, height: 300 }, { width: 250, height: 150 }] }],
  ["a last level that does not fit one tile", { levels: [{ width: 1100, height: 600 }, { width: 550, height: 300 }] }],
  ["a level past the first that fits one tile", { levels: [...levelsOf({ width: 1100, height: 600 }, 512), { width: 138, height: 75 }] }],
  ["a level that is no size", { levels: [{ width: 1100, height: 600 }, "550x300", { width: 275, height: 150 }] }],
  ["another version", { version: 2 }],
  ["no version", { version: undefined }],
] as const) {
  test(`a meta with ${name} is refused`, () => {
    assert.equal(parsePyramid(meta(1100, 600, change)), null);
  });
}

test("what is no meta at all is refused", () => {
  for (const value of [null, undefined, "meta", 7, [], {}]) {
    assert.equal(parsePyramid(value), null);
  }
});

test("a display range that is not two numbers for each channel refuses the meta", () => {
  const read = parsePyramid(meta(100, 100, { channels: 2, display_range: [[1, 2], [5, 6.5]] }));

  assert.deepEqual(read?.displayRange, [[1, 2], [5, 6.5]]);
  for (const ranges of [
    "none",
    undefined,
    [[1, 2]],
    [[1, 2], [3, 4], [5, 6]],
    [[1, 2], ["a", 3]],
    [[1, 2], [4, Number.POSITIVE_INFINITY]],
    [[1, 2], [3]],
    [[1, 2], [3, 4, 5]],
    [[1, 2], null],
  ]) {
    assert.equal(parsePyramid(meta(100, 100, { channels: 2, display_range: ranges })), null, JSON.stringify(ranges));
  }
});

test("a pyramid written as a meta again reads as the same pyramid, and holds nothing else", () => {
  const written = syntheticMeta({ width: 3000, height: 2200, channels: 3 }, "/raw/s1.tif");
  const pyramid = parsePyramid({ ...written, extra: { nested: true } });
  assert.ok(pyramid !== null);

  const again = metaOf(pyramid);
  assert.deepEqual(Object.keys(again).sort(), ["channels", "display_range", "height", "levels", "tile_size", "version", "width"]);
  assert.deepEqual(parsePyramid(again), pyramid);
});
