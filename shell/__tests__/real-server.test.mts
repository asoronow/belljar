// The real server, started as the app starts it, with a home of its own. It runs only when
// BELLJAR_REAL_SERVER is 1 (`npm run test:real`): it needs the interpreter of the app's
// environment, or the one BELLJAR_PYTHON names. No model is loaded and nothing is downloaded.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { once } from "node:events";
import { copyFile, mkdir, mkdtemp, readdir, realpath, rm, utimes } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import type { InvokeOutcome } from "../api.mjs";
import type { Progress } from "./flow-bridge.mjs";
import { flowBridge, type FlowBridge as Bridge } from "./flow-bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { serverCommand } from "../main/server-command.mjs";
import { readTileMeta } from "../main/tiles.mjs";
import { AGE_RANGES } from "../shared/ages.mjs";
import { parseAgeRanges } from "../renderer/atlases-model.mjs";
import { parseDefaults, resetParams, setParams, shownFields } from "../renderer/defaults-model.mjs";
import { DEFAULTS_FIELDS } from "../shared/defaults-fields.mjs";
import { parseRecent, parseStatus } from "../renderer/projects-model.mjs";
import { parseSections, tilesAnswer } from "../renderer/section-model.mjs";
import { parseAtlasFiles, parseModelFiles, parseSystem } from "../renderer/setup-model.mjs";

const wanted = process.env["BELLJAR_REAL_SERVER"] === "1";
const APP_ROOT = join(import.meta.dirname, "..", "..");

// A multi-channel 16-bit image for each name, written by the interpreter the server runs on.
const WRITE_IMAGES = `
import sys
import numpy as np
import tifffile
folder, count, width, height, channels = sys.argv[1], *map(int, sys.argv[2:6])
ramp = np.linspace(1, 60000, width * height * channels).astype(np.uint16).reshape(channels, height, width)
for index in range(count):
    tifffile.imwrite(f"{folder}/section_{index + 1:03d}.tif", np.roll(ramp, index * 37, axis=2), photometric="minisblack", metadata={"axes": "CYX"})
`;

let scratch = "";
let client: RpcClient | null = null;
let bridge: Bridge | null = null;
const progress: Progress[] = [];

function resultOf(outcome: InvokeOutcome, what: string): unknown {
  assert.ok(outcome.ok, `${what}: ${outcome.ok ? "" : outcome.error.message}`);
  return outcome.result;
}

async function ask(method: string, params?: Record<string, unknown>): Promise<InvokeOutcome> {
  assert.ok(bridge !== null);
  return bridge(method, params);
}

before(async () => {
  if (!wanted) {
    return;
  }
  scratch = await realpath(await mkdtemp(join(tmpdir(), "belljar-real-")));
  const images = join(scratch, "images");
  const project = join(scratch, "project");
  const home = join(scratch, "home");
  // The server keeps its settings and its recent projects in the home it finds. A command a
  // developer set in place of the server's would make this a run against something else.
  const { BELLJAR_SERVER_COMMAND: _replaced, ...inherited } = process.env;
  const env = { ...inherited, HOME: home, USERPROFILE: home };
  const command = serverCommand({ platform: process.platform, homeDir: homedir(), appRoot: APP_ROOT, env, allowOverrides: true });
  await mkdir(images, { recursive: true });
  await mkdir(home, { recursive: true });
  const written = spawnSync(command.command, ["-c", WRITE_IMAGES, images, "3", "700", "500", "3"], { env: command.env, encoding: "utf8" });
  assert.equal(written.status, 0, `The interpreter ${command.command} could not write the images: ${written.stderr}`);

  const made = new RpcClient(command);
  client = made;
  const chosen = [images, project];
  const built: Bridge = flowBridge({
    request: (method, params, options) => made.request(method, params, options),
    cancel: (id) => made.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => {
      made.start();
    },
    chooseFolder: () => Promise.resolve(chosen.shift() ?? null),
    readTileMeta: (folder, stem) => readTileMeta(folder, stem, (asked) => built.knowsFolder(asked)),
  });
  bridge = built;
  built.on("progress", (told) => progress.push(told));
  made.start();
  while (made.status !== "ready") {
    const [status] = await once(made, "status");
    assert.notEqual(status, "failed", "The server did not start");
  }
  await built("shell.chooseFolder", { purpose: "images" });
  await built("shell.chooseFolder", { purpose: "project" });
});

after(async () => {
  if (client !== null) {
    await client.stop();
  }
  if (scratch !== "") {
    await rm(scratch, { recursive: true, force: true });
  }
});

test("the real server answers a ping and tells of its files, its atlases and the machine", { skip: !wanted }, async () => {
  assert.equal((await ask("ping")).ok, true);

  const models = parseModelFiles(resultOf(await ask("models.status"), "models.status"));
  const atlas = resultOf(await ask("atlas.status"), "atlas.status");
  const system = parseSystem(resultOf(await ask("system.status"), "system.status"));

  assert.ok(models !== null && models.length > 0);
  assert.ok(parseAtlasFiles(atlas) !== null);
  assert.deepEqual(Object.keys(parseAgeRanges(atlas) ?? {}).sort(), [...AGE_RANGES].sort());
  assert.ok(system !== null && system.freeBytes !== null);
});

test("the settings of the real server are changed, refused and reset in its own home", { skip: !wanted }, async () => {
  const fresh = parseDefaults(resultOf(await ask("settings.get"), "settings.get"));
  assert.ok(fresh !== null);
  assert.deepEqual(shownFields(fresh), [...DEFAULTS_FIELDS], "every field of the panel is a setting of the server");
  assert.deepEqual([fresh.problem, fresh.kept], [null, []]);

  const set = parseDefaults(resultOf(await ask("settings.set", setParams("detection.tile_size", 512)), "settings.set"));
  assert.deepEqual([set?.values["detection.tile_size"], set?.kept], [512, ["detection.tile_size"]]);
  assert.deepEqual(await readdir(join(scratch, "home", ".belljar")).then((names) => names.includes("settings.json")), true);

  const refused = await ask("settings.set", setParams("detection.confidence_threshold", 1.5));
  assert.ok(!refused.ok);
  assert.equal(refused.error.code, -32602);
  assert.match(refused.error.message, /^Invalid params for settings\.set: detection\.confidence_threshold: /);

  const reset = parseDefaults(resultOf(await ask("settings.reset", resetParams("detection.tile_size")), "settings.reset"));
  assert.deepEqual([reset?.values["detection.tile_size"], reset?.kept], [640, []]);
});

test("a project is made of generated images, opened, and listed among the recent ones", { skip: !wanted }, async () => {
  const images = join(scratch, "images");
  const folder = join(scratch, "project");
  progress.length = 0;

  const created = resultOf(await ask("project.create", { folder, images, name: "Real" }), "project.create");

  assert.deepEqual(parseSections(created).map((section) => section.stem), ["section_001", "section_002", "section_003"]);
  assert.deepEqual(
    progress.map((told) => [told.method, told.current, told.total, told.section]),
    [
      ["project.create", 0, 0, null],
      ["project.create", 0, 3, "section_001"],
      ["project.create", 1, 3, "section_002"],
      ["project.create", 2, 3, "section_003"],
      ["project.create", 3, 3, null],
    ],
  );
  const opened = resultOf(await ask("project.open", { folder }), "project.open");
  assert.equal(parseSections(opened).length, 3);
  assert.equal(parseStatus(resultOf(await ask("project.status", { folder }), "project.status"))?.sectionCount, 3);
  const recent = parseRecent(resultOf(await ask("projects.recent"), "projects.recent"));
  assert.deepEqual(recent?.map((project) => [project.folder, project.name]), [[folder, "Real"]]);

  const again = await ask("project.create", { folder, images });
  assert.ok(!again.ok);
  assert.equal(again.error.code, -32602);
});

test("the tiles of a section are built by the real server and read as a pyramid of its image", { skip: !wanted }, async () => {
  const folder = join(scratch, "project");
  progress.length = 0;

  const built = resultOf(await ask("view.build_tiles", { folder, sections: ["section_001"] }), "view.build_tiles");

  assert.deepEqual(built, { built: ["section_001"], current: [], failed: [] });
  assert.deepEqual(
    progress.map((told) => [told.method, told.current, told.total, told.section]),
    [
      ["view.build_tiles", 0, 0, null],
      ["view.build_tiles", 0, 1, "section_001"],
      ["view.build_tiles", 1, 1, null],
    ],
  );
  const answer = tilesAnswer(resultOf(await ask("shell.tileMeta", { folder, stem: "section_001" }), "shell.tileMeta"));
  assert.ok(answer.tiles === "ready");
  assert.deepEqual([answer.pyramid.width, answer.pyramid.height, answer.pyramid.channels], [700, 500, 3]);
  const other = tilesAnswer(resultOf(await ask("shell.tileMeta", { folder, stem: "section_002" }), "shell.tileMeta"));
  assert.equal(other.tiles, "none");
});

test("the window and the real server agree on which tiles are to be built again", { skip: !wanted }, async () => {
  const folder = join(scratch, "project");
  const stem = "section_002";
  const raw = join(scratch, "images", `${stem}.tif`);
  const projected = join(folder, "max", `${stem}.tif`);
  const tiles = async (): Promise<string> => tilesAnswer(resultOf(await ask("shell.tileMeta", { folder, stem }), "shell.tileMeta")).tiles;
  const build = async (): Promise<unknown> => resultOf(await ask("view.build_tiles", { folder, sections: [stem] }), "view.build_tiles");
  const built = { built: [stem], current: [], failed: [] };
  const current = { built: [], current: [stem], failed: [] };
  const told = async (): Promise<unknown> => {
    assert.ok(client !== null);
    return client.call("view.tiles_status", { folder, sections: [stem] }, { timeoutMs: 5_000 });
  };
  const stands = (state: string): unknown => ({ sections: [{ section: stem, tiles: state }] });
  assert.deepEqual(await told(), stands("none"));

  assert.deepEqual(await build(), built);
  assert.deepEqual([await tiles(), await build()], ["ready", current]);

  // An image the server prefers appears in the project.
  await mkdir(join(folder, "max"), { recursive: true });
  await copyFile(raw, projected);
  assert.deepEqual([await tiles(), await build()], ["stale", built]);
  assert.deepEqual([await tiles(), await build()], ["ready", current], "both read the same time of change of the image");

  // That image changes.
  await utimes(projected, new Date(), new Date(Date.now() + 5_000));
  assert.deepEqual([await tiles(), await build()], ["stale", built]);
  assert.deepEqual([await tiles(), await build()], ["ready", current]);

  // The image as it was read is kept outside the project: the server alone tells of it.
  await rm(projected);
  assert.deepEqual([await tiles(), await build()], ["ready", built]);
  assert.deepEqual(await told(), stands("current"));
  await utimes(raw, new Date(), new Date(Date.now() + 5_000));
  assert.deepEqual(await told(), stands("stale"));
  assert.deepEqual([await tiles(), await build()], ["ready", built]);

  const unknown = await ask("view.build_tiles", { folder, sections: ["nothing"] });
  assert.ok(!unknown.ok);
  assert.deepEqual([unknown.error.code, unknown.error.message], [-32602, "the project has no section 'nothing'"]);
});
