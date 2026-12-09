import assert from "node:assert/strict";
import { test } from "node:test";

import { parseTileUrl } from "../main/tiles.mjs";
import {
  IDENTITY,
  KEPT_BYTES,
  KEPT_TILES,
  MAX_SCALE,
  TINTS,
  affineOnto,
  cssMatrix,
  defaultChannels,
  fitView,
  isGray,
  keptTiles,
  layersOf,
  libraryView,
  parsePyramid,
  pictureKey,
  pixelAt,
  screenAffine,
  sourceShape,
  tileKey,
  tileOfLibrary,
  tileSizeOf,
  tilesBase,
  tileUrl,
  tintCss,
  tintName,
  toScreen,
  toSection,
  viewOfLibrary,
  zoomText,
  type Pyramid,
} from "../renderer/viewer-model.mjs";
import { syntheticMeta } from "./synthetic-pyramid.mjs";

const VIEWER = { width: 1000, height: 600 };

function pyramid(width = 3000, height = 2200, channels = 3): Pyramid {
  const read = parsePyramid(syntheticMeta({ width, height, channels }, "/raw/s1.tif"));
  assert.ok(read !== null);
  return read;
}

function close(actual: number, expected: number): void {
  assert.ok(Math.abs(actual - expected) < 1e-9, `${String(actual)} is not ${String(expected)}`);
}

test("the library is told the size of the section, its tiles, and levels counted from the coarsest", () => {
  assert.deepEqual(sourceShape(pyramid()), { width: 3000, height: 2200, tileSize: 512, tileOverlap: 0, minLevel: 0, maxLevel: 3 });
  assert.deepEqual(sourceShape(pyramid(400, 300)), { width: 400, height: 300, tileSize: 512, tileOverlap: 0, minLevel: 0, maxLevel: 0 });
  assert.equal(sourceShape(pyramid(30_000, 20_000, 6)).maxLevel, 6);
});

test("the highest level of the library is our level 0, and its level 0 our coarsest", () => {
  const section = pyramid();

  assert.deepEqual(tileOfLibrary(section, 3, 5, 4), { level: 0, col: 5, row: 4 });
  assert.deepEqual(tileOfLibrary(section, 2, 2, 2), { level: 1, col: 2, row: 2 });
  assert.deepEqual(tileOfLibrary(section, 0, 0, 0), { level: 3, col: 0, row: 0 });
});

test("the library halves a level as we do, so each of its levels has the tiles ours has", () => {
  for (const section of [pyramid(), pyramid(30_000, 20_000, 6), pyramid(1025, 513, 1), pyramid(7, 4097, 1)]) {
    const { maxLevel, width, height, tileSize } = sourceShape(section);
    for (let libraryLevel = 0; libraryLevel <= maxLevel; libraryLevel++) {
      // What the library works out for a level: the size of the section times two to the level below the highest.
      const scale = 1 / 2 ** (maxLevel - libraryLevel);
      const cols = Math.ceil((width * scale) / tileSize);
      const rows = Math.ceil((height * scale) / tileSize);
      const ours = section.levels[maxLevel - libraryLevel];
      assert.ok(ours !== undefined);
      assert.equal(cols, Math.ceil(ours.width / tileSize), `columns of level ${String(libraryLevel)}`);
      assert.equal(rows, Math.ceil(ours.height / tileSize), `rows of level ${String(libraryLevel)}`);
      assert.notEqual(tileOfLibrary(section, libraryLevel, cols - 1, rows - 1), null);
      assert.equal(tileOfLibrary(section, libraryLevel, cols, 0), null);
      assert.equal(tileOfLibrary(section, libraryLevel, 0, rows), null);
    }
  }
});

test("a tile the pyramid does not have is no tile", () => {
  const section = pyramid();

  assert.equal(tileOfLibrary(section, 4, 0, 0), null, "above the full size");
  assert.equal(tileOfLibrary(section, -1, 0, 0), null);
  assert.equal(tileOfLibrary(section, 3, -1, 0), null);
  assert.equal(tileOfLibrary(section, 3, 0.5, 0), null);
  assert.equal(tileOfLibrary(section, 3, 6, 0), null, "past the last column");
  assert.equal(tileOfLibrary(section, 3, 0, 5), null, "past the last row");
});

test("the tiles of the last column and row are cut short", () => {
  const section = pyramid();

  assert.deepEqual(tileSizeOf(section, { level: 0, col: 0, row: 0 }), { width: 512, height: 512 });
  assert.deepEqual(tileSizeOf(section, { level: 0, col: 5, row: 4 }), { width: 440, height: 152 });
  assert.deepEqual(tileSizeOf(section, { level: 3, col: 0, row: 0 }), { width: 375, height: 275 });
  assert.deepEqual(tileSizeOf(section, { level: 9, col: 0, row: 0 }), { width: 0, height: 0 });
});

test("a tile is addressed under the folder and the section, each as one segment, as the app serves it", () => {
  const base = tilesBase("/data/cohort b/brain#6", "s 01");
  const tile = tileOfLibrary(pyramid(), 2, 1, 2);
  assert.ok(tile !== null);

  assert.equal(base, "tiles/%2Fdata%2Fcohort%20b%2Fbrain%236/s%2001");
  assert.equal(tileKey(2, tile), "2/1/1_2");
  assert.equal(tileUrl(base, tileKey(2, tile), 4), `${base}/2/1/1_2.png?v=4`);
  assert.equal(tileUrl(base, tileKey(2, tile), 4, 2), `${base}/2/1/1_2.png?v=4.2`);
  assert.deepEqual(parseTileUrl(`belljar://app/${tileUrl(base, tileKey(2, tile), 4, 2)}`), {
    folder: "/data/cohort b/brain#6",
    stem: "s 01",
    file: ["2", "1", "1_2.png"],
  });
});

test("a view of ours and a view of the library answer to each other", () => {
  const section = pyramid();
  const view = { centerX: 1200, centerY: 900, scale: 0.5 };

  const held = libraryView(view, section, VIEWER);

  close(held.x, 0.4);
  close(held.y, 0.3);
  close(held.zoom, 1.5);
  const back = viewOfLibrary(held, section, VIEWER);
  close(back.centerX, 1200);
  close(back.centerY, 900);
  close(back.scale, 0.5);
});

test("the zoom of the library that fits the width of the section is one, whatever the height", () => {
  const section = pyramid(30_000, 20_000, 6);

  close(libraryView({ centerX: 15_000, centerY: 10_000, scale: 1000 / 30_000 }, section, VIEWER).zoom, 1);
  close(libraryView({ centerX: 15_000, centerY: 10_000, scale: 1 }, section, VIEWER).zoom, 30);
  close(viewOfLibrary({ x: 0.5, y: 1 / 3, zoom: 30 }, section, VIEWER).centerY, 10_000);
});

test("the fitted view shows the whole section, centred, with a margin", () => {
  const view = fitView(pyramid(), VIEWER);

  close(view.centerX, 1500);
  close(view.centerY, 1100);
  close(view.scale, (600 * 0.92) / 2200);
  assert.equal(fitView({ width: 10, height: 10 }, VIEWER).scale, MAX_SCALE);
  assert.equal(fitView(pyramid(), { width: 0, height: 0 }).scale, 1);
});

test("a point of the screen and a pixel of the section answer to each other", () => {
  const view = { centerX: 1500, centerY: 1100, scale: 0.5 };

  assert.deepEqual(toSection(view, VIEWER, { x: 500, y: 300 }), { x: 1500, y: 1100 });
  assert.deepEqual(toSection(view, VIEWER, { x: 0, y: 0 }), { x: 500, y: 500 });
  assert.deepEqual(toScreen(view, VIEWER, { x: 500, y: 500 }), { x: 0, y: 0 });
  const there = toScreen(view, VIEWER, toSection(view, VIEWER, { x: 123, y: 45 }));
  close(there.x, 123);
  close(there.y, 45);
});

test("one channel is gray, and several take colours that differ", () => {
  assert.deepEqual(defaultChannels(1), [{ visible: true, tint: [1, 1, 1] }]);
  const three = defaultChannels(3);
  assert.deepEqual(three.map((setting) => tintName(setting.tint)), ["Blue", "Green", "Red"]);
  assert.equal(new Set(defaultChannels(6).map((setting) => tintCss(setting.tint))).size, 6);
  assert.equal(tintCss([1, 0.5, 0]), "rgb(255, 128, 0)");
  assert.equal(tintCss([2, -1, 0.2]), "rgb(255, 0, 51)");
  assert.equal(tintName([0.1, 0.2, 0.3]), "Custom");
  assert.equal(TINTS[0]?.name, "Gray");
});

test("the layers of a picture are the channels shown, in order, that the pyramid has", () => {
  const section = pyramid(3000, 2200, 2);
  const settings = [
    { visible: true, tint: [1, 0, 0] },
    { visible: false, tint: [0, 1, 0] },
    { visible: true, tint: [0, 0, 1] },
  ] as const;

  assert.deepEqual(layersOf(settings, section), [{ channel: 0, tint: [1, 0, 0] }]);
  assert.deepEqual(layersOf(defaultChannels(2), section).map((layer) => layer.channel), [0, 1]);
  assert.deepEqual(layersOf([], section), []);
  assert.equal(isGray([1, 1, 1]), true);
  assert.equal(isGray([1, 1, 0.99]), false);
});

test("the picture of a tile is kept under a name that changes with the building, the channels shown and their tints", () => {
  const tile = { level: 1, col: 2, row: 3 };
  const layers = layersOf(defaultChannels(3), pyramid());
  const name = pictureKey("tiles/a/s1", 4, layers, tile);

  assert.equal(name, pictureKey("tiles/a/s1", 4, layersOf(defaultChannels(3), pyramid()), tile));
  const others = [
    pictureKey("tiles/a/s1", 5, layers, tile),
    pictureKey("tiles/a/s2", 4, layers, tile),
    pictureKey("tiles/a/s1", 4, layers.slice(1), tile),
    pictureKey("tiles/a/s1", 4, [{ channel: 0, tint: [1, 1, 1] }, ...layers.slice(1)], tile),
    pictureKey("tiles/a/s1", 4, [], tile),
    pictureKey("tiles/a/s1", 4, layers, { ...tile, level: 2 }),
    pictureKey("tiles/a/s1", 4, layers, { ...tile, col: 3 }),
    pictureKey("tiles/a/s1", 4, layers, { ...tile, row: 2 }),
  ];
  assert.equal(new Set([name, ...others]).size, others.length + 1);
  assert.equal(name.includes(" "), false);
});

test("an overlay is placed in the section and follows the view on the screen", () => {
  const view = { centerX: 1500, centerY: 1100, scale: 0.5 };
  const onto = affineOnto({ width: 300, height: 220 }, { x: 0, y: 0, width: 3000, height: 2200 });

  assert.deepEqual(onto, [10, 0, 0, 10, 0, 0]);
  assert.deepEqual(screenAffine(view, VIEWER, onto), [5, 0, 0, 5, -250, -250]);
  assert.deepEqual(screenAffine(view, VIEWER, IDENTITY), [0.5, 0, 0, 0.5, -250, -250]);
  assert.deepEqual(screenAffine(view, VIEWER, [0, 2, -2, 0, 1500, 1100]), [0, 1, -1, 0, 500, 300], "a quarter turn about the centre");
  assert.equal(cssMatrix([5, 0, 0, 5, -250, -250.5]), "matrix(5, 0, 0, 5, -250, -250.5)");
  assert.equal(cssMatrix([1 / 3, 0, 0, 1e-9, 0, 0]), "matrix(0.333333, 0, 0, 0, 0, 0)", "no exponent, which CSS would not read");
});

test("the zoom and the pixel under the pointer are told in a few characters", () => {
  assert.equal(zoomText(1), "100%");
  assert.equal(zoomText(0.254), "25%");
  assert.equal(zoomText(0.0312), "3.1%");
  assert.deepEqual(pixelAt({ width: 3000, height: 2200 }, { x: 12.7, y: 0.2 }), { x: 12, y: 0 });
  assert.equal(pixelAt({ width: 3000, height: 2200 }, { x: -0.1, y: 5 }), null);
  assert.equal(pixelAt({ width: 3000, height: 2200 }, { x: 3000, y: 5 }), null);
});

test("the count of tiles kept follows the size of a tile within a budget of bytes", () => {
  const [least, most] = KEPT_TILES;

  assert.equal(keptTiles(512), 256);
  assert.equal(keptTiles(1024), 64);
  assert.equal(keptTiles(64), most, "never more than the most");
  assert.equal(keptTiles(4096), least, "never fewer than fill a window");
  assert.equal(keptTiles(512, 64 * 1024 * 1024), 64);
  assert.equal(keptTiles(0), least);
  assert.ok(keptTiles(512) * 512 * 512 * 4 <= KEPT_BYTES);
});
