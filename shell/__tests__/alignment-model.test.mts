import assert from "node:assert/strict";
import { test } from "node:test";

import { alignmentHash, fitWithin, folderOfAlignmentHash, labelPixel, opacityOf, regionText, thumbnailTiles } from "../renderer/alignment-model.mjs";
import { toLabels } from "../renderer/label-edits-model.mjs";

test("a point of the section is a pixel of its labels, a region is told by its acronym and name, and a hash names its project", () => {
  assert.deepEqual(labelPixel({ x: 1500, y: 2199 }, { width: 3000, height: 2200 }, { width: 300, height: 220 }), { x: 150, y: 219 });
  assert.deepEqual(toLabels({ x: 4000, y: 9000 }, { width: 4000, height: 4400 }, { width: 300, height: 220 }), { x: 300, y: 220 });
  assert.equal(regionText({ id: 5, acronym: "VISp", name: "Primary visual area" }), "VISp · Primary visual area");
  assert.deepEqual([opacityOf("70"), opacityOf("400"), opacityOf("x")], [0.7, 1, 1]);
  assert.equal(folderOfAlignmentHash(alignmentHash("/data/brain")), "/data/brain");
  assert.equal(folderOfAlignmentHash("#alignment/"), null);
});

test("a thumbnail is made of the one tile of each channel at the smallest level, fitted whole into its box", () => {
  const levels = [
    { width: 3000, height: 2200 },
    { width: 375, height: 275 },
  ];

  assert.deepEqual(thumbnailTiles({ channels: 2, levels }), ["0/1/0_0", "1/1/0_0"]);
  assert.deepEqual(thumbnailTiles({ channels: 2, levels: [] }), []);
  assert.deepEqual(fitWithin({ width: 375, height: 275 }, { width: 240, height: 160 }), { x: 11, y: 0, width: 218, height: 160 });
  assert.deepEqual(fitWithin({ width: 100, height: 400 }, { width: 240, height: 160 }), { x: 100, y: 0, width: 40, height: 160 });
});
