import assert from "node:assert/strict";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { CONTENT_SECURITY_POLICY, STYLE_NONCE_META, contentSecurityPolicy } from "../main/assets.mjs";
import { createServe } from "../main/serve.mjs";
import { tilesBase } from "../renderer/viewer-model.mjs";
import { grayPng } from "./synthetic-pyramid.mjs";

const ORIGIN = "belljar://app/";
const TILE = grayPng(2, 2, new Uint8Array([0, 85, 170, 255]));
let root = "";
let renderer = "";
let project = "";
let serve: (request: Request) => Promise<Response> = () => Promise.reject(new Error("not made"));
const asked: string[] = [];

function get(url: string): Promise<Response> {
  return serve(new Request(url));
}

function tileUrl(folder: string, rest = "0/0/0_0.png"): string {
  return `${ORIGIN}${tilesBase(folder, "s1")}/${rest}`;
}

before(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "belljar-serve-")));
  renderer = join(root, "renderer");
  project = join(root, "brain");
  await mkdir(join(project, "tiles", "s1", "0", "0"), { recursive: true });
  await writeFile(join(project, "tiles", "s1", "0", "0", "0_0.png"), TILE);
  await writeFile(join(project, "tiles", "s1", "meta.json"), "{}");
  // A file of the window at the very path a tile is asked for by.
  const shadow = join(renderer, "tiles", encodeURIComponent(project), "s1", "0", "0");
  await mkdir(shadow, { recursive: true });
  await writeFile(join(shadow, "0_0.png"), "a file of the window");
  await mkdir(join(renderer, "tiles", "plain", "s1", "0", "0"), { recursive: true });
  await writeFile(join(renderer, "tiles", "plain", "s1", "0", "0", "0_0.png"), "a file of the window");
  await writeFile(join(renderer, "tiles", "page.html"), "<p>a file of the window</p>");
  await writeFile(join(renderer, "index.html"), `<!doctype html>${STYLE_NONCE_META}`);
  await writeFile(join(renderer, "app.mjs"), "export {};");
  serve = createServe({
    rendererRoot: renderer,
    knowsFolder: (folder) => {
      asked.push(folder);
      return folder === project;
    },
  });
});

after(async () => {
  await rm(root, { recursive: true, force: true });
});

test("a tile of a known project is answered as an image that is not kept", async () => {
  const response = await get(tileUrl(project));

  assert.equal(response.status, 200);
  assert.deepEqual(Object.fromEntries(response.headers), {
    "cache-control": "no-store",
    "content-security-policy": CONTENT_SECURITY_POLICY,
    "content-type": "image/png",
    "x-content-type-options": "nosniff",
  });
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), TILE);
});

test("a tile is answered whatever the query that tells its tries apart", async () => {
  const response = await get(`${tileUrl(project)}?v=3.2`);

  assert.equal(response.status, 200);
  assert.deepEqual(Buffer.from(await response.arrayBuffer()), TILE);
});

test("a tile that is not there is not found, and nothing is said of why", async () => {
  const response = await get(tileUrl(project, "0/0/7_7.png"));

  assert.equal(response.status, 404);
  assert.equal(await response.text(), "");
  assert.equal(response.headers.get("content-type"), null);
});

test("a tile of a folder the window does not know is not found, though the file is there", async () => {
  const other = join(root, "other");
  await mkdir(join(other, "tiles", "s1", "0", "0"), { recursive: true });
  await writeFile(join(other, "tiles", "s1", "0", "0", "0_0.png"), TILE);
  asked.length = 0;

  const response = await get(tileUrl(other));

  assert.equal(response.status, 404);
  assert.equal(await response.text(), "");
  assert.deepEqual(asked, [other]);
});

test("the meta of a section is not answered on the tiles path", async () => {
  assert.equal((await get(tileUrl(project, "meta.json"))).status, 404);
});

test("an address of the tiles path never reaches the files of the window", async () => {
  for (const url of [
    // Decoded as a folder, this is the known project, whose tile is answered: not the file of the window beside it.
    tileUrl(project),
    `${ORIGIN}tiles/plain/s1/0/0/0_0.png`,
    `${ORIGIN}tiles/page.html`,
    `${ORIGIN}tiles/`,
    `${ORIGIN}tiles/../index.html?x`,
  ]) {
    const response = await get(url);
    const body = await response.text();
    assert.equal(body.includes("a file of the window"), false, url);
  }
  assert.equal((await get(`${ORIGIN}tiles/plain/s1/0/0/0_0.png`)).status, 404);
  assert.equal((await get(`${ORIGIN}tiles/page.html`)).status, 404);
});

test("a page is answered with a nonce of its own for styles, in its policy and in itself, and scripts stay its files alone", async () => {
  const first = await get(ORIGIN);
  const second = await get(ORIGIN);
  const nonce = /<meta name="style-nonce" content="([A-Za-z0-9+/=]{20,})" \/>/.exec(await first.text())?.[1];

  assert.ok(nonce !== undefined);
  assert.equal(first.headers.get("content-security-policy"), contentSecurityPolicy(nonce));
  assert.match(contentSecurityPolicy(nonce), /script-src 'self'; style-src 'self' 'nonce-[^']+';/);
  assert.equal(contentSecurityPolicy(nonce).includes("unsafe"), false);
  assert.notEqual(second.headers.get("content-security-policy"), first.headers.get("content-security-policy"));
});

test("a file of the window is answered with its type and the policy of the window", async () => {
  const response = await get(`${ORIGIN}app.mjs`);

  assert.equal(response.status, 200);
  assert.deepEqual(Object.fromEntries(response.headers), {
    "content-security-policy": CONTENT_SECURITY_POLICY,
    "content-type": "text/javascript; charset=utf-8",
    "x-content-type-options": "nosniff",
  });
  assert.equal(await response.text(), "export {};");
  assert.equal((await get(ORIGIN)).headers.get("content-type"), "text/html; charset=utf-8");
});

test("a file the window does not have, or may not have, is not found", async () => {
  for (const url of [`${ORIGIN}missing.mjs`, `${ORIGIN}..%2Fbrain/tiles/s1/meta.json`, "belljar://other/app.mjs"]) {
    const response = await get(url);
    assert.equal(response.status, 404, url);
    assert.equal(await response.text(), "");
  }
});
