import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, stat, symlink, truncate, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { resolveAsset } from "../main/assets.mjs";
import { META_SIZE_LIMIT, TILE_SIZE_LIMIT, isStem, isTileUrl, parseTileUrl, partsInside, readTileMeta, tileFile } from "../main/tiles.mjs";
import { tilesBase, tileUrl } from "../renderer/viewer-model.mjs";
import { grayPng, syntheticMeta } from "./synthetic-pyramid.mjs";

const ORIGIN = "belljar://app/";
const META = syntheticMeta({ width: 1100, height: 600, channels: 2 }, "/raw/s1.tif");
let root = "";
let project = "";
let outside = "";

function urlOf(folder: string, stem: string, rest: string): string {
  return `${ORIGIN}${tilesBase(folder, stem)}/${rest}`;
}

const knowsProject = (folder: string): boolean => folder === project;

async function section(stem: string, meta: string | null): Promise<string> {
  const directory = join(project, "tiles", stem);
  await mkdir(join(directory, "0", "0"), { recursive: true });
  if (meta !== null) {
    await writeFile(join(directory, "meta.json"), meta);
  }
  return directory;
}

before(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "belljar-tiles-")));
  project = join(root, "brain 6");
  outside = join(root, "outside");
  const s1 = await section("s1", JSON.stringify(META));
  await mkdir(outside, { recursive: true });
  await writeFile(join(s1, "0", "0", "0_0.png"), grayPng(2, 2, new Uint8Array([0, 85, 170, 255])));
  await writeFile(join(project, "project.json"), "{}");
  await writeFile(join(outside, "0_0.png"), "secret");
  await writeFile(join(outside, "meta.json"), JSON.stringify(META));
});

after(async () => {
  await rm(root, { recursive: true, force: true });
});

const NONE = { tiles: "none" };
const UNREADABLE = { tiles: "unreadable" };

test("a tile is named by the folder, the section and its place among the tiles", () => {
  assert.deepEqual(parseTileUrl(urlOf("/data/brain 6", "s 01", "2/3/10_7.png")), {
    folder: "/data/brain 6",
    stem: "s 01",
    file: ["2", "3", "10_7.png"],
  });
});

test("the address the viewer makes for a tile is one the app reads, whatever its revision", () => {
  const url = `${ORIGIN}${tileUrl(tilesBase("/data/brain#6?x", "s1"), "0/2/1_0", 7, 2)}`;

  assert.deepEqual(parseTileUrl(url)?.file, ["0", "2", "1_0.png"]);
  assert.equal(parseTileUrl(url)?.folder, "/data/brain#6?x");
  assert.equal(isTileUrl(url), true);
});

for (const [name, url] of [
  ["the meta of a section", urlOf("/data/brain", "s1", "meta.json")],
  ["a file that is no tile", urlOf("/data/brain", "s1", "0/0/0_0.jpg")],
  ["another file of the section", urlOf("/data/brain", "s1", "notes.txt")],
  ["a tile outside a level", urlOf("/data/brain", "s1", "0/0_0.png")],
  ["a path below a tile", urlOf("/data/brain", "s1", "0/0/0/0_0.png")],
  ["a channel that is no number", urlOf("/data/brain", "s1", "a/0/0_0.png")],
  ["a negative level", urlOf("/data/brain", "s1", "0/-1/0_0.png")],
  ["a tile with a sign", urlOf("/data/brain", "s1", "0/0/+1_0.png")],
  ["an encoded way up in the tile", urlOf("/data/brain", "s1", "0/0/..%2F..%2F0_0.png")],
  ["a way up in place of the channel", `${ORIGIN}tiles/%2Fdata%2Fbrain/s1/%2E%2E/0/0_0.png`],
  ["an encoded slash in the level", urlOf("/data/brain", "s1", "0/0%2F..%2F0/0_0.png")],
  ["a section with a dot", urlOf("/data/brain", "..", "0/0/0_0.png")],
  ["a section with a slash", `${ORIGIN}tiles/%2Fdata%2Fbrain/a%2Fb/0/0/0_0.png`],
  ["a section with a backslash", `${ORIGIN}tiles/%2Fdata%2Fbrain/a%5Cb/0/0/0_0.png`],
  ["no section", `${ORIGIN}tiles/%2Fdata%2Fbrain/0/0/0_0.png`],
  ["a folder that is not absolute", `${ORIGIN}tiles/data%2Fbrain/s1/0/0/0_0.png`],
  ["a folder with a null", `${ORIGIN}tiles/%2Fdata%00/s1/0/0/0_0.png`],
  ["a folder that does not decode", `${ORIGIN}tiles/%E0%A4%A/s1/0/0/0_0.png`],
  ["another host", "belljar://other/tiles/%2Fdata%2Fbrain/s1/0/0/0_0.png"],
  ["another scheme", "https://app/tiles/%2Fdata%2Fbrain/s1/0/0/0_0.png"],
  ["no address", "not a url"],
] as const) {
  test(`${name} names no tile`, () => {
    assert.equal(parseTileUrl(url), null);
  });
}

test("the tiles path is no file of the window, and the files of the window are no tiles", () => {
  assert.equal(isTileUrl(`${ORIGIN}app.mjs`), false);
  assert.equal(isTileUrl(`${ORIGIN}tiles`), false);
  assert.equal(isTileUrl(`${ORIGIN}tiles/anything`), true);
  assert.equal(resolveAsset("/opt/app/shell/renderer", urlOf("/data/brain", "s1", "meta.json")), null);
});

test("a tile of a known project is found, and its meta read as a checked pyramid", async () => {
  const tile = parseTileUrl(urlOf(project, "s1", "0/0/0_0.png"));
  assert.ok(tile !== null);

  assert.equal(await tileFile(tile, knowsProject), join(project, "tiles", "s1", "0", "0", "0_0.png"));
  const meta = await readTileMeta(project, "s1", knowsProject);
  assert.deepEqual(meta, {
    tiles: "ready",
    meta: {
      version: 1,
      width: 1100,
      height: 600,
      channels: 2,
      tile_size: 512,
      levels: META["levels"],
      display_range: META["display_range"],
    },
  });
  assert.equal(meta.tiles === "ready" && "source" in meta.meta, false, "what a viewer does not read stays behind");
});

/** The meta of tiles made of an image, with its size and its time of change as the text given. */
function metaOf(path: string, size: string, mtimeNs: string, kind = "source", extra: Record<string, unknown> = {}): string {
  return JSON.stringify({ ...extra, ...META, source: { kind, path, size_bytes: "SIZE", mtime_ns: "TIME" } })
    .replace('"size_bytes":"SIZE"', `"size_bytes":${size}`)
    .replace('"mtime_ns":"TIME"', `"mtime_ns":${mtimeNs}`);
}

/** How the tiles of a section of its own stand under a meta. */
async function standing(stem: string, meta: string): Promise<string> {
  await section(stem, meta);
  return (await readTileMeta(project, stem, knowsProject)).tiles;
}

/** A file in the project, with a time of change whose nanoseconds a number does not hold exactly. */
async function image(...parts: string[]): Promise<{ size: string; mtimeNs: bigint }> {
  const path = join(project, ...parts);
  await mkdir(join(path, ".."), { recursive: true });
  await writeFile(path, "image");
  await utimes(path, 1_796_861_626, 1_796_861_626.523);
  const found = await stat(path, { bigint: true });
  return { size: String(found.size), mtimeNs: found.mtimeNs };
}

test("tiles are stale once the image in the project they were made of changes in size or in time", async () => {
  const { size, mtimeNs } = await image("kept", "s7.tif");

  assert.equal(await standing("same", metaOf("kept/s7.tif", size, String(mtimeNs))), "ready");
  assert.equal(await standing("touched", metaOf("kept/s7.tif", size, String(mtimeNs + 1n))), "stale");
  assert.equal(await standing("grown", metaOf("kept/s7.tif", "6", String(mtimeNs))), "stale");
  assert.equal(await standing("gone", metaOf("kept/nothing.tif", "5", "1")), "ready", "an image that is gone cannot be built from again");
  const stale = await readTileMeta(project, "touched", knowsProject);
  assert.equal(stale.tiles === "stale" && stale.meta["width"], 1100);
});

test("an image the meta names outside the project is not looked at", async () => {
  const away = join(outside, "raw.tif");
  await writeFile(away, "image");
  await symlink(away, join(project, "leaving.tif"));
  await symlink(outside, join(project, "leaving"));

  for (const path of [
    away,
    "../outside/raw.tif",
    "kept/../../outside/raw.tif",
    "//host/share/raw.tif",
    "\\\\host\\share\\raw.tif",
    "C:\\raw.tif",
    "C:raw.tif",
    "kept\\s7.tif",
    "leaving.tif",
    "leaving/raw.tif",
    "kept//s7.tif",
    "./kept/s7.tif",
    "kept/s7.tif\u0000",
    "",
  ]) {
    assert.equal(await standing("named", metaOf(path, "1", "1")), "ready", JSON.stringify(path));
  }
  for (const [path, parts] of [
    ["max/s1.tif", ["max", "s1.tif"]],
    ["/max/s1.tif", null],
    ["..", null],
    ["a/../b", null],
    ["a\\b", null],
    ["//host/x", null],
    ["\\\\host\\x", null],
    ["c:/x", null],
    [7, null],
  ] as const) {
    assert.deepEqual(partsInside(path), parts, JSON.stringify(path));
  }
});

test("the time of change is that of the source, read as a whole number and no other", async () => {
  const { size, mtimeNs } = await image("kept", "s8.tif");
  const other = String(mtimeNs + 5n);

  assert.equal(await standing("first", metaOf("kept/s8.tif", size, String(mtimeNs), "source", { mtime_ns: 1, before: { mtime_ns: 2 } })), "ready");
  assert.equal(await standing("differs", metaOf("kept/s8.tif", size, other, "source", { mtime_ns: Number(mtimeNs / 1000n) })), "stale");
  for (const written of ["1e18", "12.5", `${other}.0`, `"${other}"`, `-${other}`, "null", `[${other}]`]) {
    assert.equal(await standing("odd", metaOf("kept/s8.tif", size, written)), "ready", written);
  }
});

test("tiles are stale once an image the server prefers to theirs is in the project", async () => {
  const kept = await image("kept", "s9.tif");
  const meta = (kind: string): string => metaOf("kept/s9.tif", kept.size, String(kept.mtimeNs), kind);

  assert.equal(await standing("p1", meta("source")), "ready");
  await image("max", "p2.tif");
  assert.equal(await standing("p2", meta("source")), "stale");
  assert.equal(await standing("p2", meta("max")), "ready");
  await image("sharpened", "p3.tif");
  assert.equal(await standing("p3", meta("source")), "stale");
  assert.equal(await standing("p3", meta("max")), "stale");
  assert.equal(await standing("p3", meta("sharpened")), "ready");
  assert.equal(await standing("p3", meta("other")), "ready", "a kind the window does not know is left to the server");
  await mkdir(join(project, "sharpened", "p4.tif"), { recursive: true });
  assert.equal(await standing("p4", meta("max")), "ready", "a folder is no image");
  await symlink(join(outside, "raw.tif"), join(project, "sharpened", "p5.tif"));
  assert.equal(await standing("p5", meta("max")), "ready", "a link out of the project is no image of it");
});

test("nothing is given of a folder the window does not know", async () => {
  const tile = parseTileUrl(urlOf(project, "s1", "0/0/0_0.png"));
  assert.ok(tile !== null);

  assert.equal(await tileFile(tile, () => false), null);
  assert.deepEqual(await readTileMeta(project, "s1", () => false), NONE);
  assert.equal(await tileFile({ ...tile, folder: join(project, "tiles") }, knowsProject), null);
});

test("a tile or a meta that is not there is not given", async () => {
  const absent = parseTileUrl(urlOf(project, "s1", "0/0/5_5.png"));
  const folder = parseTileUrl(urlOf(project, "s1", "0/0/0_0.png"));
  assert.ok(absent !== null && folder !== null);
  await mkdir(join(project, "tiles", "dir", "0", "0", "0_0.png"), { recursive: true });

  assert.equal(await tileFile(absent, knowsProject), null);
  assert.equal(await tileFile({ ...folder, stem: "dir" }, knowsProject), null, "a folder named as a tile");
  assert.deepEqual(await readTileMeta(project, "s2", knowsProject), NONE);
});

for (const [name, meta] of [
  ["half written", '{"version": 1, "wid'],
  ["of another version", JSON.stringify({ ...META, version: 2 })],
  ["with a size out of bounds", JSON.stringify({ ...META, width: 2_000_000 })],
  ["with levels that are not its halves", JSON.stringify({ ...META, levels: [{ width: 1100, height: 600 }] })],
  ["that is no object", '"meta"'],
  ["with a range that is no pair of numbers", JSON.stringify({ ...META, display_range: [[0, 1], ["low", 1]] })],
] as const) {
  test(`a meta ${name} is there and unreadable`, async () => {
    const stem = `bad ${name}`;
    await section(stem, meta);

    assert.deepEqual(await readTileMeta(project, stem, knowsProject), UNREADABLE);
  });
}

test("a meta larger than a meta can be is not read", async () => {
  const padded = JSON.stringify({ ...META, padding: "x".repeat(META_SIZE_LIMIT) });
  await section("large", padded);
  await section("limit", JSON.stringify({ ...META, padding: "" }));
  const atLimit = join(project, "tiles", "limit", "meta.json");
  const text = await readFile(atLimit, "utf8");
  await writeFile(atLimit, text.replace('"padding":""', `"padding":"${"x".repeat(META_SIZE_LIMIT - text.length)}"`));

  assert.deepEqual(await readTileMeta(project, "large", knowsProject), UNREADABLE);
  assert.equal((await readFile(atLimit)).length, META_SIZE_LIMIT);
  assert.equal((await readTileMeta(project, "limit", knowsProject)).tiles, "ready");
});

test("a tile larger than a tile can be is not given", async () => {
  const directory = await section("heavy", null);
  const within = join(directory, "0", "0", "0_0.png");
  const beyond = join(directory, "0", "0", "1_0.png");
  await writeFile(within, "");
  await writeFile(beyond, "");
  // Sparse files: they take no room on the disk.
  await truncate(within, TILE_SIZE_LIMIT);
  await truncate(beyond, TILE_SIZE_LIMIT + 1);

  assert.equal(await tileFile({ folder: project, stem: "heavy", file: ["0", "0", "0_0.png"] }, knowsProject), within);
  assert.equal(await tileFile({ folder: project, stem: "heavy", file: ["0", "0", "1_0.png"] }, knowsProject), null);
});

test("a link that leads out of the tiles of the project is not followed", async () => {
  await symlink(outside, join(project, "tiles", "linked"));
  const s3 = await section("s3", null);
  await symlink(join(outside, "0_0.png"), join(s3, "0", "0", "0_0.png"));
  await symlink(join(project, "project.json"), join(s3, "0", "0", "1_0.png"));
  await mkdir(join(outside, "0", "0"), { recursive: true });
  await writeFile(join(outside, "0", "0", "0_0.png"), "secret");

  assert.equal(await tileFile({ folder: project, stem: "linked", file: ["0", "0", "0_0.png"] }, knowsProject), null);
  assert.equal(await tileFile({ folder: project, stem: "s3", file: ["0", "0", "0_0.png"] }, knowsProject), null);
  assert.equal(await tileFile({ folder: project, stem: "s3", file: ["0", "0", "1_0.png"] }, knowsProject), null, "a file of the project outside its tiles");
  assert.deepEqual(await readTileMeta(project, "linked", knowsProject), NONE);
  assert.equal(JSON.parse(await readFile(join(project, "tiles", "linked", "meta.json"), "utf8")).width, 1100, "the link itself leads to a meta");
});

test("a link inside the tiles of the project is followed", async () => {
  await symlink(join(project, "tiles", "s1"), join(project, "tiles", "alias"));

  assert.equal(
    await tileFile({ folder: project, stem: "alias", file: ["0", "0", "0_0.png"] }, knowsProject),
    join(project, "tiles", "s1", "0", "0", "0_0.png"),
  );
  assert.equal((await readTileMeta(project, "alias", knowsProject)).tiles, "ready");
});

test("a request made by hand cannot leave the tiles of the section", async () => {
  assert.equal(await tileFile({ folder: project, stem: "s1", file: ["..", "..", "project.json"] }, knowsProject), null);
  assert.equal(await tileFile({ folder: project, stem: "../..", file: ["0", "0", "0_0.png"] }, knowsProject), null);
  assert.equal(await tileFile({ folder: project, stem: "s1", file: ["0", "..", "0_0.png"] }, knowsProject), null);
  assert.deepEqual(await readTileMeta(project, "..", knowsProject), NONE);
  assert.deepEqual(await readTileMeta(project, "s1/../s1", knowsProject), NONE);
});

test("the name of a section has no dot, slash or backslash", () => {
  for (const stem of ["s1", "Animal42_s001", "brain 6 – s1"]) {
    assert.equal(isStem(stem), true, stem);
  }
  for (const stem of ["", ".", "..", "a.b", "a/b", "a\\b", "a\0b", 7, null]) {
    assert.equal(isStem(stem), false, String(stem));
  }
});
