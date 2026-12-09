import assert from "node:assert/strict";
import { test } from "node:test";

import {
  IDENTITY,
  MAX_SCALE,
  TINTS,
  actualSizeView,
  affineOnto,
  clampView,
  defaultChannels,
  deviceAffine,
  deviceRect,
  fitView,
  levelFor,
  minScale,
  panned,
  parsePyramid,
  pixelAt,
  tileKey,
  tileRect,
  tilesBase,
  tileUrl,
  tintCss,
  tintName,
  toScreen,
  toSection,
  visibleRect,
  visibleTiles,
  zoomText,
  zoomedAbout,
  type Pyramid,
} from "../renderer/viewer-model.mjs";
import { levelSizes, syntheticMeta } from "./synthetic-pyramid.mjs";

const META = syntheticMeta({ width: 3000, height: 2200, channels: 3 }, "/raw/s1.tif");
const VIEWPORT = { width: 1000, height: 600 };

function pyramid(meta: unknown = META): Pyramid {
  const read = parsePyramid(meta);
  assert.ok(read !== null);
  return read;
}

function close(actual: number, expected: number): void {
  assert.ok(Math.abs(actual - expected) < 1e-9, `${String(actual)} is not ${String(expected)}`);
}

test("the meta of a section is read as its pyramid", () => {
  assert.deepEqual(pyramid(), {
    width: 3000,
    height: 2200,
    channels: 3,
    tileSize: 512,
    levels: [
      { width: 3000, height: 2200 },
      { width: 1500, height: 1100 },
      { width: 750, height: 550 },
      { width: 375, height: 275 },
    ],
    displayRange: [
      [120, 4000],
      [160, 4900],
      [200, 5800],
    ],
  });
});

for (const [name, change] of [
  ["another version", { version: 2 }],
  ["no levels", { levels: [] }],
  ["a first level that is not the full size", { levels: [{ width: 1500, height: 1100 }] }],
  ["a level that is not half the one before", { levels: [{ width: 3000, height: 2200 }, { width: 1000, height: 1100 }] }],
  ["a width that is no whole number", { width: 3000.5 }],
  ["no channel", { channels: 0 }],
  ["a tile of no size", { tile_size: 0 }],
  ["levels that are not sizes", { levels: ["3000x2200"] }],
] as const) {
  test(`a meta with ${name} is not drawn`, () => {
    assert.equal(parsePyramid({ ...META, ...change }), null);
  });
}

test("what is no meta at all is not drawn", () => {
  for (const value of [null, "meta", [], {}]) {
    assert.equal(parsePyramid(value), null);
  }
});

test("odd sizes halve rounding up, down to one pixel", () => {
  const meta = { version: 1, width: 1025, height: 3, channels: 1, tile_size: 512, levels: levelSizes(1025, 3, 512) };

  assert.deepEqual(pyramid(meta).levels, [
    { width: 1025, height: 3 },
    { width: 513, height: 2 },
    { width: 257, height: 1 },
  ]);
  assert.deepEqual(pyramid(meta).displayRange, []);
});

test("the level drawn is the coarsest that has a pixel for every pixel of the device", () => {
  const section = pyramid();

  assert.equal(levelFor(section, 1, 1), 0);
  assert.equal(levelFor(section, 4, 1), 0);
  assert.equal(levelFor(section, 0.51, 1), 0);
  assert.equal(levelFor(section, 0.5, 1), 1);
  assert.equal(levelFor(section, 0.26, 1), 1);
  assert.equal(levelFor(section, 0.25, 1), 2);
  assert.equal(levelFor(section, 0.125, 1), 3);
  assert.equal(levelFor(section, 0.01, 1), 3);
  assert.equal(levelFor(section, 0, 1), 3);
});

test("a dense screen draws a finer level at the same scale", () => {
  const section = pyramid();

  assert.equal(levelFor(section, 0.25, 2), 1);
  assert.equal(levelFor(section, 0.5, 2), 0);
  assert.equal(levelFor(section, 0.125, 1.5), 2);
});

test("the fitted view shows the whole section, centred, with a margin", () => {
  const section = pyramid();
  const view = fitView(section, VIEWPORT);

  assert.equal(view.centerX, 1500);
  assert.equal(view.centerY, 1100);
  close(view.scale, (600 * 0.92) / 2200);
  assert.deepEqual(visibleRect(view, section, VIEWPORT), { x: 0, y: 0, width: 3000, height: 2200 });
  assert.equal(fitView(section, { width: 0, height: 0 }).scale, 1);
  assert.equal(fitView({ width: 4, height: 4 }, VIEWPORT).scale, MAX_SCALE);
});

test("a point of the screen and a pixel of the section answer to each other", () => {
  const view = { centerX: 1200, centerY: 800, scale: 0.5 };

  assert.deepEqual(toSection(view, VIEWPORT, { x: 500, y: 300 }), { x: 1200, y: 800 });
  assert.deepEqual(toSection(view, VIEWPORT, { x: 0, y: 0 }), { x: 200, y: 200 });
  assert.deepEqual(toScreen(view, VIEWPORT, { x: 200, y: 200 }), { x: 0, y: 0 });
  for (const point of [
    { x: 13, y: 577 },
    { x: 999.5, y: 0.25 },
  ]) {
    const back = toScreen(view, VIEWPORT, toSection(view, VIEWPORT, point));
    close(back.x, point.x);
    close(back.y, point.y);
  }
});

test("zooming keeps the pixel under the pointer under it", () => {
  const section = pyramid();
  const view = { centerX: 1500, centerY: 1100, scale: 0.5 };
  const anchor = { x: 820, y: 140 };
  const held = toSection(view, VIEWPORT, anchor);

  for (const factor of [1.25, 2, 0.8, 0.5]) {
    const zoomed = zoomedAbout(view, section, VIEWPORT, factor, anchor);
    close(zoomed.scale, 0.5 * factor);
    const now = toSection(zoomed, VIEWPORT, anchor);
    close(now.x, held.x);
    close(now.y, held.y);
  }
});

test("the scale stops at its limits, where zooming leaves the view as it is", () => {
  const section = pyramid();
  const least = minScale(section, VIEWPORT);
  const far = { centerX: 1500, centerY: 1100, scale: least };
  const near = { centerX: 10, centerY: 10, scale: MAX_SCALE };

  close(least, fitView(section, VIEWPORT).scale / 4);
  assert.equal(zoomedAbout(far, section, VIEWPORT, 0.5, { x: 0, y: 0 }), far);
  assert.equal(zoomedAbout(near, section, VIEWPORT, 2, { x: 0, y: 0 }), near);
  assert.equal(zoomedAbout(near, section, VIEWPORT, 0.5, { x: 500, y: 300 }).scale, MAX_SCALE / 2);
  assert.equal(minScale({ width: 10, height: 10 }, VIEWPORT), 1);
});

test("a drag moves the section with the pointer, and its centre cannot leave the section", () => {
  const section = pyramid();
  const view = { centerX: 1500, centerY: 1100, scale: 0.5 };

  assert.deepEqual(panned(view, section, VIEWPORT, 100, -50), { centerX: 1300, centerY: 1200, scale: 0.5 });
  assert.deepEqual(panned(view, section, VIEWPORT, 100_000, 100_000), { centerX: 0, centerY: 0, scale: 0.5 });
  assert.deepEqual(panned(view, section, VIEWPORT, -100_000, -100_000), { centerX: 3000, centerY: 2200, scale: 0.5 });
  assert.deepEqual(clampView({ centerX: -5, centerY: 9000, scale: 99 }, section, VIEWPORT), {
    centerX: 0,
    centerY: 2200,
    scale: MAX_SCALE,
  });
  assert.deepEqual(actualSizeView({ centerX: 700, centerY: 600, scale: 0.2 }, section, VIEWPORT), {
    centerX: 700,
    centerY: 600,
    scale: 1,
  });
});

test("the part of the section in view is cut to the section", () => {
  const section = pyramid();

  assert.deepEqual(visibleRect({ centerX: 0, centerY: 0, scale: 1 }, section, VIEWPORT), { x: 0, y: 0, width: 500, height: 300 });
  assert.deepEqual(visibleRect({ centerX: 3000, centerY: 2200, scale: 2 }, section, VIEWPORT), {
    x: 2750,
    y: 2050,
    width: 250,
    height: 150,
  });
  assert.equal(visibleRect({ centerX: 9000, centerY: 9000, scale: 1 }, section, VIEWPORT), null);
});

test("a tile covers its pixels of the section, cut short at the last column and row", () => {
  const section = pyramid();

  assert.deepEqual(tileRect(section, { level: 0, col: 0, row: 0 }), { x: 0, y: 0, width: 512, height: 512 });
  assert.deepEqual(tileRect(section, { level: 0, col: 5, row: 4 }), { x: 2560, y: 2048, width: 440, height: 152 });
  assert.deepEqual(tileRect(section, { level: 1, col: 1, row: 1 }), { x: 1024, y: 1024, width: 1024, height: 1024 });
  assert.deepEqual(tileRect(section, { level: 1, col: 2, row: 2 }), { x: 2048, y: 2048, width: 952, height: 152 });
  assert.deepEqual(tileRect(section, { level: 3, col: 0, row: 0 }), { x: 0, y: 0, width: 3000, height: 2200 });
});

test("only the tiles in view are named, the nearest to the centre first", () => {
  const section = pyramid();
  const names = (level: number, view: { centerX: number; centerY: number; scale: number }): string[] =>
    visibleTiles(section, level, view, VIEWPORT).map((tile) => `${String(tile.col)}_${String(tile.row)}`);

  assert.deepEqual(names(3, fitView(section, VIEWPORT)), ["0_0"]);
  // At one to one about (700, 600) the view runs from 200 to 1200 across and 300 to 900 down.
  assert.deepEqual(names(0, { centerX: 700, centerY: 600, scale: 1 }), ["1_1", "1_0", "0_1", "0_0", "2_1", "2_0"]);
  assert.deepEqual(names(0, { centerX: 2990, centerY: 2190, scale: 4 }), ["5_4"]);
  assert.equal(names(0, fitView(section, VIEWPORT)).length, 30);
  assert.deepEqual(names(1, { centerX: 1500, centerY: 1100, scale: 0.5 }).sort(), ["0_0", "0_1", "1_0", "1_1", "2_0", "2_1"]);
  assert.deepEqual(names(0, { centerX: 9000, centerY: 9000, scale: 1 }), []);
  assert.deepEqual(names(9, fitView(section, VIEWPORT)), []);
});

test("a view that ends on the edge of a tile does not name the tile beyond it", () => {
  const section = pyramid();
  const tiles = visibleTiles(section, 0, { centerX: 256, centerY: 256, scale: 1 }, { width: 512, height: 512 });

  assert.deepEqual(tiles, [{ level: 0, col: 0, row: 0 }]);
});

test("the tiles of a coarser level in view cover the tiles of a finer one, to stand in for them", () => {
  const section = pyramid();
  const view = { centerX: 700, centerY: 600, scale: 1 };
  const covered = (level: number): boolean =>
    visibleTiles(section, 0, view, VIEWPORT).every((fine) => {
      const inner = tileRect(section, fine);
      return visibleTiles(section, level, view, VIEWPORT).some((coarse) => {
        const outer = tileRect(section, coarse);
        return outer.x <= inner.x && outer.y <= inner.y && outer.x + outer.width >= inner.x + inner.width && outer.y + outer.height >= inner.y + inner.height;
      });
    });

  for (const level of [1, 2, 3]) {
    assert.equal(covered(level), true, `level ${String(level)}`);
  }
});

test("a tile is addressed under the folder and the section, each as one segment", () => {
  const base = tilesBase("/data/cohort b/brain#6", "s 01");
  const key = tileKey(2, { level: 1, col: 3, row: 0 });

  assert.equal(base, "tiles/%2Fdata%2Fcohort%20b%2Fbrain%236/s%2001");
  assert.equal(key, "2/1/3_0");
  assert.equal(tileUrl(base, key, 4), `${base}/2/1/3_0.png?v=4`);
  assert.equal(tileUrl(base, key, 4, 2), `${base}/2/1/3_0.png?v=4.2`);
});

test("neighbouring tiles meet on whole device pixels", () => {
  const section = pyramid();
  const view = { centerX: 1234.56, centerY: 987.65, scale: 0.37 };

  for (const pixelRatio of [1, 1.5, 2]) {
    const left = deviceRect(view, VIEWPORT, pixelRatio, tileRect(section, { level: 0, col: 1, row: 1 }));
    const right = deviceRect(view, VIEWPORT, pixelRatio, tileRect(section, { level: 0, col: 2, row: 1 }));
    const below = deviceRect(view, VIEWPORT, pixelRatio, tileRect(section, { level: 0, col: 1, row: 2 }));

    for (const value of [left.x, left.y, left.width, left.height]) {
      assert.ok(Number.isInteger(value));
    }
    assert.equal(left.x + left.width, right.x);
    assert.equal(left.y + left.height, below.y);
  }
});

test("one channel is gray, and several take colours that differ", () => {
  assert.deepEqual(defaultChannels(1), [{ visible: true, tint: [1, 1, 1] }]);
  const three = defaultChannels(3);
  assert.deepEqual(three.map((channel) => tintName(channel.tint)), ["Blue", "Green", "Red"]);
  assert.ok(three.every((channel) => channel.visible));
  assert.equal(defaultChannels(8).length, 8);
  assert.equal(tintName(defaultChannels(8)[6]?.tint ?? [0, 0, 0]), "Blue");
  assert.equal(new Set(TINTS.map((named) => named.name)).size, TINTS.length);
  assert.equal(tintCss([1, 0.5, 0]), "rgb(255, 128, 0)");
  assert.equal(tintCss([2, -1, 1]), "rgb(255, 0, 255)");
  assert.equal(tintName([0.1, 0.2, 0.3]), "Custom");
});

test("an overlay is placed in the section and drawn through the view", () => {
  const view = { centerX: 1500, centerY: 1100, scale: 0.5 };
  const onto = affineOnto({ width: 300, height: 220 }, { x: 0, y: 0, width: 3000, height: 2200 });

  assert.deepEqual(onto, [10, 0, 0, 10, 0, 0]);
  assert.deepEqual(deviceAffine(view, VIEWPORT, 2, onto), [10, 0, 0, 10, -500, -500]);
  assert.deepEqual(deviceAffine(view, VIEWPORT, 1, IDENTITY), [0.5, 0, 0, 0.5, -250, -250]);
  // A quarter turn about the origin, then moved: the corner of the image lands where the view puts that pixel.
  const turned = deviceAffine(view, VIEWPORT, 1, [0, 1, -1, 0, 1500, 1100]);
  assert.deepEqual(turned, [0, 0.5, -0.5, 0, 500, 300]);
});

test("the zoom and the pixel under the pointer are told in a few characters", () => {
  assert.equal(zoomText(1), "100%");
  assert.equal(zoomText(0.2509), "25%");
  assert.equal(zoomText(0.0625), "6.3%");
  assert.equal(zoomText(16), "1600%");
  assert.deepEqual(pixelAt({ width: 3000, height: 2200 }, { x: 12.9, y: 0.2 }), { x: 12, y: 0 });
  assert.equal(pixelAt({ width: 3000, height: 2200 }, { x: -0.1, y: 5 }), null);
  assert.equal(pixelAt({ width: 3000, height: 2200 }, { x: 3000, y: 5 }), null);
  assert.deepEqual(pixelAt({ width: 3000, height: 2200 }, { x: 2999.9, y: 2199.9 }), { x: 2999, y: 2199 });
});
