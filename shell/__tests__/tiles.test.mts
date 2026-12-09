import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { resolveAsset } from "../main/assets.mjs";
import { isStem, isTileUrl, parseTileUrl, readTileMeta, tileFile } from "../main/tiles.mjs";
import { tilesBase, tileUrl } from "../renderer/viewer-model.mjs";
import { grayPng } from "./synthetic-pyramid.mjs";

const ORIGIN = "belljar://app/";
let root = "";
let project = "";
let outside = "";

function urlOf(folder: string, stem: string, rest: string): string {
  return `${ORIGIN}${tilesBase(folder, stem)}/${rest}`;
}

const knowsProject = (folder: string): boolean => folder === project;

before(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "belljar-tiles-")));
  project = join(root, "brain 6");
  outside = join(root, "outside");
  await mkdir(join(project, "tiles", "s1", "0", "0"), { recursive: true });
  await mkdir(outside, { recursive: true });
  await writeFile(join(project, "tiles", "s1", "meta.json"), JSON.stringify({ version: 1 }));
  await writeFile(join(project, "tiles", "s1", "0", "0", "0_0.png"), grayPng(2, 2, new Uint8Array([0, 85, 170, 255])));
  await writeFile(join(project, "project.json"), "{}");
  await writeFile(join(outside, "0_0.png"), "secret");
  await writeFile(join(outside, "meta.json"), JSON.stringify({ secret: true }));
});

after(async () => {
  await rm(root, { recursive: true, force: true });
});

test("the meta and a tile of a section are named by the folder, the section and the place of the tile", () => {
  assert.deepEqual(parseTileUrl(urlOf("/data/brain 6", "s1", "meta.json")), {
    folder: "/data/brain 6",
    stem: "s1",
    file: ["meta.json"],
    contentType: "application/json; charset=utf-8",
  });
  assert.deepEqual(parseTileUrl(urlOf("/data/brain 6", "s 01", "2/3/10_7.png")), {
    folder: "/data/brain 6",
    stem: "s 01",
    file: ["2", "3", "10_7.png"],
    contentType: "image/png",
  });
});

test("the address the viewer makes for a tile is one the app reads, whatever its revision", () => {
  const url = `${ORIGIN}${tileUrl(tilesBase("/data/brain#6?x", "s1"), "0/2/1_0", 7, 2)}`;

  assert.deepEqual(parseTileUrl(url)?.file, ["0", "2", "1_0.png"]);
  assert.equal(parseTileUrl(url)?.folder, "/data/brain#6?x");
  assert.equal(isTileUrl(url), true);
});

for (const [name, url] of [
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
  ["a section with a dot", urlOf("/data/brain", "..", "meta.json")],
  ["a section with a slash", `${ORIGIN}tiles/%2Fdata%2Fbrain/a%2Fb/meta.json`],
  ["a section with a backslash", `${ORIGIN}tiles/%2Fdata%2Fbrain/a%5Cb/meta.json`],
  ["no section", `${ORIGIN}tiles/%2Fdata%2Fbrain/meta.json`],
  ["a folder that is not absolute", `${ORIGIN}tiles/data%2Fbrain/s1/meta.json`],
  ["a folder with a null", `${ORIGIN}tiles/%2Fdata%00/s1/meta.json`],
  ["a folder that does not decode", `${ORIGIN}tiles/%E0%A4%A/s1/meta.json`],
  ["another host", "belljar://other/tiles/%2Fdata%2Fbrain/s1/meta.json"],
  ["another scheme", "https://app/tiles/%2Fdata%2Fbrain/s1/meta.json"],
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

test("a tile of a known project is served as an image, and its meta as JSON", async () => {
  const tile = parseTileUrl(urlOf(project, "s1", "0/0/0_0.png"));
  const meta = parseTileUrl(urlOf(project, "s1", "meta.json"));
  assert.ok(tile !== null && meta !== null);

  assert.deepEqual(await tileFile(tile, knowsProject), {
    path: join(project, "tiles", "s1", "0", "0", "0_0.png"),
    contentType: "image/png",
  });
  assert.deepEqual(await tileFile(meta, knowsProject), {
    path: join(project, "tiles", "s1", "meta.json"),
    contentType: "application/json; charset=utf-8",
  });
  assert.deepEqual(await readTileMeta(project, "s1", knowsProject), { version: 1 });
});

test("nothing is served of a folder the window does not know", async () => {
  const tile = parseTileUrl(urlOf(project, "s1", "0/0/0_0.png"));
  assert.ok(tile !== null);

  assert.equal(await tileFile(tile, () => false), null);
  assert.equal(await readTileMeta(project, "s1", () => false), null);
  assert.equal(await tileFile({ ...tile, folder: join(project, "tiles") }, knowsProject), null);
});

test("a tile or a meta that is not there is not served", async () => {
  const absent = parseTileUrl(urlOf(project, "s1", "0/0/5_5.png"));
  const unbuilt = parseTileUrl(urlOf(project, "s2", "meta.json"));
  assert.ok(absent !== null && unbuilt !== null);

  assert.equal(await tileFile(absent, knowsProject), null);
  assert.equal(await tileFile(unbuilt, knowsProject), null);
  assert.equal(await readTileMeta(project, "s2", knowsProject), null);
});

test("a meta that is half written reads as none", async () => {
  await mkdir(join(project, "tiles", "torn"), { recursive: true });
  await writeFile(join(project, "tiles", "torn", "meta.json"), '{"version": 1, "wid');

  assert.equal(await readTileMeta(project, "torn", knowsProject), null);
});

test("a link that leads out of the tiles of the project is not followed", async () => {
  await symlink(outside, join(project, "tiles", "linked"));
  await mkdir(join(project, "tiles", "s3", "0", "0"), { recursive: true });
  await symlink(join(outside, "0_0.png"), join(project, "tiles", "s3", "0", "0", "0_0.png"));
  await symlink(join(project, "project.json"), join(project, "tiles", "s3", "meta.json"));
  const viaFolder = parseTileUrl(urlOf(project, "linked", "meta.json"));
  const viaFile = parseTileUrl(urlOf(project, "s3", "0/0/0_0.png"));
  const upward = parseTileUrl(urlOf(project, "s3", "meta.json"));
  assert.ok(viaFolder !== null && viaFile !== null && upward !== null);

  assert.equal(await tileFile(viaFolder, knowsProject), null);
  assert.equal(await tileFile(viaFile, knowsProject), null);
  assert.equal(await tileFile(upward, knowsProject), null, "a file of the project outside its tiles");
  assert.equal(await readTileMeta(project, "linked", knowsProject), null);
  assert.equal((await readFile(join(project, "tiles", "linked", "meta.json"), "utf8")).includes("secret"), true);
});

test("a link inside the tiles of the project is followed", async () => {
  await symlink(join(project, "tiles", "s1"), join(project, "tiles", "alias"));
  const named = parseTileUrl(urlOf(project, "alias", "0/0/0_0.png"));
  assert.ok(named !== null);

  assert.equal((await tileFile(named, knowsProject))?.path, join(project, "tiles", "s1", "0", "0", "0_0.png"));
});

test("a request made by hand cannot leave the tiles of the section", async () => {
  const made = { folder: project, stem: "s1", file: ["..", "..", "project.json"], contentType: "image/png" };

  assert.equal(await tileFile(made, knowsProject), null);
  assert.equal(await tileFile({ ...made, stem: "../..", file: ["project.json"] }, knowsProject), null);
  assert.equal(await readTileMeta(project, "..", knowsProject), null);
});

test("the name of a section has no dot, slash or backslash", () => {
  for (const stem of ["s1", "Animal42_s001", "brain 6 – s1"]) {
    assert.equal(isStem(stem), true, stem);
  }
  for (const stem of ["", ".", "..", "a.b", "a/b", "a\\b", "a\0b", 7, null]) {
    assert.equal(isStem(stem), false, String(stem));
  }
});
