// The tiles of a section from the stand-in server to the files the window is served.
import assert from "node:assert/strict";
import { mkdtemp, readFile, realpath, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, afterEach, test } from "node:test";

import { isRecord } from "../api.mjs";
import type { Progress } from "./flow-bridge.mjs";
import { flowBridge, type FlowBridge as Bridge } from "./flow-bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { parseTileUrl, readTileMeta, tileFile } from "../main/tiles.mjs";
import { buildFailure, isSuperseded, parseSections, tilesAnswer } from "../renderer/section-model.mjs";
import { sourceShape, tileKey, tileOfLibrary, tileSizeOf, tilesBase, tileUrl } from "../renderer/viewer-model.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const IMAGE = { FAKE_SERVER_IMAGE_WIDTH: "1100", FAKE_SERVER_IMAGE_HEIGHT: "600", FAKE_SERVER_IMAGE_CHANNELS: "2" };

const started: RpcClient[] = [];
const scratch: string[] = [];

async function shell(env: Record<string, string> = {}): Promise<{ bridge: Bridge; client: RpcClient; folder: string }> {
  const folder = await realpath(await mkdtemp(join(tmpdir(), "belljar-view-")));
  scratch.push(folder);
  const client = new RpcClient({
    command: process.execPath,
    args: [FAKE_SERVER],
    env: { ...process.env, ...IMAGE, FAKE_SERVER_PROJECT_DIR: folder, ...env },
  });
  started.push(client);
  const bridge: Bridge = flowBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => {
      client.start();
    },
    chooseFolder: () => Promise.resolve(null),
    readTileMeta: (asked, stem) => readTileMeta(asked, stem, (known) => bridge.knowsFolder(known)),
  });
  client.start();
  assert.equal((await bridge("projects.recent", undefined)).ok, true);
  return { bridge, client, folder };
}

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

after(async () => {
  for (const folder of scratch) {
    await rm(folder, { recursive: true, force: true });
  }
});

function size(png: Buffer): { width: number; height: number; depth: number; colour: number } {
  assert.deepEqual(png.subarray(0, 8), PNG);
  return { width: png.readUInt32BE(16), height: png.readUInt32BE(20), depth: png.readUInt8(24), colour: png.readUInt8(25) };
}

test("a section has no tiles until they are built, and then every tile of its pyramid is served", async () => {
  const { bridge, folder } = await shell();
  const progress: Progress[] = [];
  bridge.on("progress", (told) => progress.push(told));
  const opened = await bridge("project.open", { folder });
  assert.ok(opened.ok);
  assert.equal(parseSections(opened.result)[0]?.alignment.size, "1100 × 600");

  assert.deepEqual(await bridge("shell.tileMeta", { folder, stem: "s1" }), { ok: true, result: { tiles: "none" } });
  const built = await bridge("view.build_tiles", { folder, sections: ["s1"] });
  assert.ok(built.ok);
  assert.deepEqual(built.result, { built: ["s1"], current: [], failed: [] });
  assert.equal(buildFailure(built.result, "s1"), null);
  assert.deepEqual(
    progress.map((told) => [told.method, told.current, told.total, told.section]),
    [
      ["view.build_tiles", 0, 0, null],
      ["view.build_tiles", 0, 1, "s1"],
      ["view.build_tiles", 1, 1, null],
    ],
  );

  const meta = await bridge("shell.tileMeta", { folder, stem: "s1" });
  assert.ok(meta.ok);
  const answer = tilesAnswer(meta.result);
  assert.ok(answer.tiles === "ready");
  const { pyramid } = answer;
  assert.deepEqual(pyramid.levels, [
    { width: 1100, height: 600 },
    { width: 550, height: 300 },
    { width: 275, height: 150 },
  ]);
  const base = tilesBase(folder, "s1");
  let served = 0;
  const { maxLevel, width, height, tileSize } = sourceShape(pyramid);
  for (let channel = 0; channel < pyramid.channels; channel++) {
    for (let libraryLevel = 0; libraryLevel <= maxLevel; libraryLevel++) {
      // Every tile the library asks for at a level, by the count of tiles it works out for it.
      const scale = 1 / 2 ** (maxLevel - libraryLevel);
      for (let row = 0; row < Math.ceil((height * scale) / tileSize); row++) {
        for (let col = 0; col < Math.ceil((width * scale) / tileSize); col++) {
          const tile = tileOfLibrary(pyramid, libraryLevel, col, row);
          assert.ok(tile !== null);
          const named = parseTileUrl(`belljar://app/${tileUrl(base, tileKey(channel, tile), 1)}`);
          assert.ok(named !== null);
          const file = await tileFile(named, (known) => bridge.knowsFolder(known));
          assert.ok(file !== null, tileKey(channel, tile));
          assert.deepEqual(size(await readFile(file)), { ...tileSizeOf(pyramid, tile), depth: 8, colour: 0 });
          served += 1;
        }
      }
    }
  }
  assert.equal(served, 2 * (6 + 2 + 1));
  assert.equal(await tileFile({ folder, stem: "s1", file: ["0", "0", "3_0.png"] }, (known) => bridge.knowsFolder(known)), null);
});

test("the server tells how the tiles of every section stand, as its contract says", async () => {
  const { bridge, client, folder } = await shell({ FAKE_SERVER_SECTIONS: "4", FAKE_SERVER_TILES_STATE: "s3:stale,s4:unreadable" });
  const contract: unknown = JSON.parse(await readFile(join(import.meta.dirname, "fixtures", "tiles-contract.json"), "utf8"));
  assert.ok(isRecord(contract) && isRecord(contract["tiles_status"]));
  const told = contract["tiles_status"]["sections"];
  assert.ok(Array.isArray(told) && told.every(isRecord));
  const built = await bridge("view.build_tiles", { folder, sections: ["s1"] });
  assert.ok(built.ok);

  const answer = await client.call("view.tiles_status", { folder }, { timeoutMs: 5_000 });

  assert.deepEqual(answer, {
    sections: [
      { section: "s1", tiles: "current", detection_tiles: null },
      { section: "s2", tiles: "none", detection_tiles: null },
      { section: "s3", tiles: "stale", detection_tiles: null },
      { section: "s4", tiles: "unreadable", detection_tiles: null },
    ],
  });
  assert.ok(isRecord(answer) && Array.isArray(answer["sections"]));
  const rows: unknown[] = answer["sections"];
  assert.deepEqual(
    rows.map((row) => (isRecord(row) ? [Object.keys(row).sort(), row["tiles"]] : null)),
    told.map((row) => [Object.keys(row).sort(), row["tiles"]]),
  );
  assert.deepEqual(await client.call("view.tiles_status", { folder, sections: ["s2"] }, { timeoutMs: 5_000 }), {
    sections: [{ section: "s2", tiles: "none", detection_tiles: null }],
  });
  await assert.rejects(client.call("view.tiles_status", { folder, sections: ["s9"] }, { timeoutMs: 5_000 }), /no section/);
});

test("tiles asked for again are current, and a section the project has not is refused", async () => {
  const { bridge, folder } = await shell();

  const first = await bridge("view.build_tiles", { folder, sections: ["s1"] });
  const again = await bridge("view.build_tiles", { folder, sections: ["s1", "s2"] });
  const unknown = await bridge("view.build_tiles", { folder, sections: ["s1", "nothing"] });

  assert.deepEqual(first, { ok: true, result: { built: ["s1"], current: [], failed: [] } });
  assert.deepEqual(again, { ok: true, result: { built: ["s2"], current: ["s1"], failed: [] } });
  assert.deepEqual(unknown, { ok: false, error: { kind: "failed", code: -32602, message: "the project has no section 'nothing'" } });
});

test("a build that fails tells the error of the server for the section", async () => {
  const { bridge, folder } = await shell({ FAKE_SERVER_BUILD_FAILS: "1" });

  const built = await bridge("view.build_tiles", { folder, sections: ["s2"] });

  assert.ok(built.ok);
  assert.equal(buildFailure(built.result, "s2"), "s2.tif cannot be read as an image");
  assert.deepEqual(await bridge("shell.tileMeta", { folder, stem: "s2" }), { ok: true, result: { tiles: "none" } });
});

test("a build the window stops is answered as cancelled and leaves no tiles", async () => {
  const { bridge, folder } = await shell({ FAKE_SERVER_BUILD_STEP_MS: "50" });
  const first = new Promise<void>((resolve) => {
    bridge.once("progress", () => {
      resolve();
    });
  });

  const building = bridge("view.build_tiles", { folder, sections: ["s1"] });
  await first;
  assert.deepEqual(await bridge("shell.cancel", { method: "view.build_tiles" }), { ok: true, result: { cancelled: 1 } });
  const outcome = await building;

  assert.equal(isSuperseded(outcome), true);
  assert.deepEqual(await bridge("shell.tileMeta", { folder, stem: "s1" }), { ok: true, result: { tiles: "none" } });
});

test("a newer query of the atlas takes the place of a waiting one, which is set aside without a failure", async () => {
  const { bridge } = await shell({ FAKE_SERVER_SLICE_MS: "80" });
  const slice = { ap: 5400, angle_x: 0, angle_y: 0 };

  const older = bridge("view.atlas_slice", slice);
  const region = bridge("view.region_at", { ...slice, x: 10, y: 10 });
  const newer = bridge("view.atlas_slice", { ...slice, ap: 5500 });
  const [first, second, named] = await Promise.all([older, newer, region]);

  assert.equal(isSuperseded(first), true);
  assert.ok(second.ok && named.ok, "a query of another method is not set aside");
  assert.deepEqual(named.result, { id: 315, acronym: "Isocortex", name: "Isocortex" });
  const result = second.result;
  assert.ok(typeof result === "object" && result !== null && "outlines_png" in result && "reference_png" in result);
  assert.ok("width" in result && "height" in result && "pixel_um" in result);
  assert.ok(typeof result.outlines_png === "string" && typeof result.reference_png === "string");
  assert.deepEqual(size(Buffer.from(result.outlines_png, "base64")), { width: 228, height: 160, depth: 8, colour: 6 });
  assert.deepEqual(size(Buffer.from(result.reference_png, "base64")), { width: 228, height: 160, depth: 8, colour: 0 });
  assert.deepEqual([result.width, result.height], [228, 160]);
});

test("a point outside the brain is no region", async () => {
  const { bridge } = await shell();

  const outcome = await bridge("view.region_at", { ap: 5400, angle_x: 0, angle_y: 0, x: -4, y: 10 });

  assert.deepEqual(outcome, { ok: true, result: { id: 0, acronym: null, name: null } });
});
