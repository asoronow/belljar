// The metas of the real tile builder, as its own test wrote them to the fixture, read by the
// parser of the window. The Python test of the same fixture fails when the builder writes
// otherwise, so a change on that side arrives here.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { isRecord } from "../api.mjs";
import { levelsOf, metaOf, parsePyramid } from "../renderer/pyramid.mjs";
import { tilesAnswer } from "../renderer/section-model.mjs";

const FIXTURE = join(import.meta.dirname, "fixtures", "tiles-contract.json");

interface Contract {
  readonly tileSize: number;
  readonly metas: readonly Record<string, unknown>[];
  readonly levels: readonly Record<string, unknown>[];
}

async function contract(): Promise<Contract> {
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));
  const { tile_size: tileSize, metas, levels } = read;
  assert.ok(typeof tileSize === "number" && Array.isArray(metas) && Array.isArray(levels));
  assert.ok(metas.every(isRecord) && levels.every(isRecord));
  return { tileSize, metas, levels };
}

test("every meta the builder writes is read as the pyramid it describes", async () => {
  const { metas, tileSize } = await contract();
  assert.ok(metas.length >= 4);

  for (const meta of metas) {
    const pyramid = parsePyramid(meta);
    assert.ok(pyramid !== null, JSON.stringify(meta));
    assert.equal(pyramid.width, meta["width"]);
    assert.equal(pyramid.height, meta["height"]);
    assert.equal(pyramid.channels, meta["channels"]);
    assert.equal(pyramid.tileSize, tileSize);
    assert.deepEqual(pyramid.levels, meta["levels"]);
    assert.deepEqual(pyramid.displayRange, meta["display_range"]);
    assert.equal(pyramid.displayRange.length, pyramid.channels);
    assert.deepEqual(tilesAnswer({ tiles: "ready", meta: metaOf(pyramid) }), { tiles: "ready", pyramid });
  }
});

test("the source of a meta is named from the folder of its project and is not handed on", async () => {
  const { metas } = await contract();

  for (const meta of metas) {
    const source = meta["source"];
    assert.ok(isRecord(source) && typeof source["path"] === "string");
    assert.match(source["path"], /^raw\/[^/]+\.tif$/);
    const pyramid = parsePyramid(meta);
    assert.ok(pyramid !== null);
    assert.equal("source" in metaOf(pyramid), false);
    assert.equal("dtype" in metaOf(pyramid), false);
  }
});

test("the levels of the window are those of the builder for every size", async () => {
  const { levels, tileSize } = await contract();
  const sizes = levels.map((entry) => `${String(entry["width"])}x${String(entry["height"])}`);
  assert.deepEqual(sizes, ["1x1", "512x512", "513x513", "513x1", "3000x2200", "30000x20000"]);

  for (const entry of levels) {
    const { width, height } = entry;
    assert.ok(typeof width === "number" && typeof height === "number");
    assert.deepEqual(levelsOf({ width, height }, tileSize), entry["levels"], `${String(width)} x ${String(height)}`);
    assert.notEqual(
      parsePyramid({ version: 1, width, height, channels: 1, tile_size: tileSize, levels: entry["levels"], display_range: [[0, 1]] }),
      null,
    );
  }
});
