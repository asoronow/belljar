// The window's side of the shell on the real server, in a home of its own: what the server
// tells of the machine, its settings, a project made of generated images, and its tiles.
// No model is loaded and nothing is downloaded.
import assert from "node:assert/strict";
import { copyFile, mkdir, readFile, readdir, rm, utimes, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { isRecord, type InvokeOutcome, type JobProgress } from "../api.mjs";
import { parseTileUrl, tileFile } from "../main/tiles.mjs";
import { AGE_RANGES } from "../shared/ages.mjs";
import { parseAgeRanges } from "../renderer/atlases-model.mjs";
import { parseDefaults, resetParams, setParams, shownFields } from "../renderer/defaults-model.mjs";
import { failureSentence } from "../renderer/failure.mjs";
import { DEFAULTS_FIELDS } from "../shared/defaults-fields.mjs";
import { parseRecent, parseStatus } from "../renderer/projects-model.mjs";
import { buildFailure, parseSections, tilesAnswer } from "../renderer/section-model.mjs";
import { parseAtlasFiles, parseModelFiles, parseSystem } from "../renderer/setup-model.mjs";
import { sourceShape, tileKey, tileOfLibrary, tileSizeOf, tilesBase, tileUrl } from "../renderer/viewer-model.mjs";
import type { FixtureProject } from "../tools/fixture.mjs";
import { realShell, resultOf, type RealShell } from "./real-shell.mjs";

let shell: RealShell;
let made: FixtureProject;
let folder = "";

before(async () => {
  shell = await realShell();
  made = await shell.fixture({ stage: "images", width: 700, height: 500 });
  folder = join(shell.scratch, "project");
  await shell.choose(folder);
  await shell.ready();
});

after(async () => {
  await shell.close();
});

function failureOf(outcome: InvokeOutcome): unknown {
  return outcome.ok ? null : [outcome.error.kind, outcome.error.code, outcome.error.message];
}

test("the real server answers a ping and tells of its files, its atlases and the machine", async () => {
  assert.deepEqual(await shell.api.invoke("ping"), { ok: true, result: "pong" });

  const models = parseModelFiles(resultOf(await shell.api.invoke("models.status"), "models.status"));
  const atlas = resultOf(await shell.api.invoke("atlas.status"), "atlas.status");
  const system = parseSystem(resultOf(await shell.api.invoke("system.status"), "system.status"));

  assert.ok(models !== null && models.length > 0);
  assert.ok(parseAtlasFiles(atlas) !== null);
  assert.deepEqual(Object.keys(parseAgeRanges(atlas) ?? {}).sort(), [...AGE_RANGES].sort());
  assert.ok(system !== null && system.freeBytes !== null);
});

test("the settings of the real server are changed, refused and reset in its own home", async () => {
  const fresh = parseDefaults(resultOf(await shell.api.invoke("settings.get"), "settings.get"));
  assert.ok(fresh !== null);
  assert.deepEqual(shownFields(fresh), [...DEFAULTS_FIELDS], "every field of the panel is a setting of the server");
  assert.deepEqual([fresh.problem, fresh.kept], [null, []]);

  const set = parseDefaults(resultOf(await shell.api.invoke("settings.set", setParams("detection.tile_size", 512)), "settings.set"));
  assert.deepEqual([set?.values["detection.tile_size"], set?.kept], [512, ["detection.tile_size"]]);
  assert.deepEqual(await readdir(join(shell.home, ".belljar")).then((names) => names.includes("settings.json")), true);

  const refused = await shell.api.invoke("settings.set", setParams("detection.confidence_threshold", 1.5));
  assert.ok(!refused.ok);
  assert.equal(refused.error.code, -32602);
  assert.match(refused.error.message, /^Invalid params for settings\.set: detection\.confidence_threshold: /);

  const reset = parseDefaults(resultOf(await shell.api.invoke("settings.reset", resetParams("detection.tile_size")), "settings.reset"));
  assert.deepEqual([reset?.values["detection.tile_size"], reset?.kept], [640, []]);
});

test("a project is made of generated images under the token of its run, opened, and listed among the recent ones", async () => {
  const told: JobProgress[] = [];
  shell.frames.length = 0;

  const run = shell.api.run("project.create", { folder, images: made.images, name: "Real" });
  run.onProgress((progress) => told.push(progress));
  const created = resultOf(await run.done, "project.create");

  assert.deepEqual(parseSections(created).map((section) => section.stem), ["s1", "s2", "s3"]);
  assert.deepEqual(
    told.map((progress) => [progress.current, progress.total, progress.section, progress.started]),
    [
      [0, 0, null, true],
      [0, 3, "s1", false],
      [1, 3, "s2", false],
      [2, 3, "s3", false],
      [3, 3, null, false],
    ],
  );
  assert.deepEqual(shell.frames.map((frame) => frame.token), told.map(() => run.id));
  const opened = resultOf(await shell.api.invoke("project.open", { folder }), "project.open");
  assert.equal(parseSections(opened).length, 3);
  assert.equal(parseStatus(resultOf(await shell.api.invoke("project.status", { folder }), "project.status"))?.sectionCount, 3);
  const recent = parseRecent(resultOf(await shell.api.invoke("projects.recent"), "projects.recent"));
  assert.deepEqual(recent?.map((project) => [project.folder, project.name, project.missing]), [[folder, "Real", false]]);
});

test("what the server refuses of a project comes back in its words", async () => {
  const empty = join(shell.scratch, "empty");
  const other = join(shell.scratch, "other");
  await mkdir(empty);
  await shell.choose(empty);
  await shell.choose(other);

  const taken = await shell.api.run("project.create", { folder, images: made.images }).done;
  const noImages = await shell.api.run("project.create", { folder: other, images: empty }).done;
  const noProject = await shell.api.invoke("project.open", { folder: empty });

  assert.deepEqual(failureOf(taken), ["failed", -32602, `${folder} already holds a project`]);
  assert.deepEqual(failureOf(noImages), ["failed", -32602, `the folder holds no image: ${empty}`]);
  assert.deepEqual(failureOf(noProject), ["failed", -32602, `${empty} holds no project: there is no project.json`]);
});

test("an error inside the server reaches the window with its code, and no screen in the words of its log", async () => {
  const outcome = await shell.api.invoke("view.atlas_slice", { ap: 500, angle_x: 0, angle_y: 0 });

  assert.ok(!outcome.ok);
  assert.deepEqual([outcome.error.kind, outcome.error.code], ["failed", -32603]);
  assert.equal(failureSentence(outcome.error, "The atlas could not be shown"), "The atlas could not be shown");
});

test("the tiles of a section are built by the real server and read as a pyramid of its image", async () => {
  const told: JobProgress[] = [];

  const run = shell.api.run("view.build_tiles", { folder, sections: ["s1"] });
  run.onProgress((progress) => told.push(progress));
  const built = resultOf(await run.done, "view.build_tiles");

  assert.deepEqual(built, { built: ["s1"], current: [], failed: [] });
  assert.deepEqual(
    told.map((progress) => [progress.current, progress.total, progress.section]),
    [
      [0, 0, null],
      [0, 1, "s1"],
      [1, 1, null],
    ],
  );
  const answer = tilesAnswer(resultOf(await shell.api.invoke("shell.tileMeta", { folder, stem: "s1" }), "shell.tileMeta"));
  assert.ok(answer.tiles === "ready");
  assert.deepEqual([answer.pyramid.width, answer.pyramid.height, answer.pyramid.channels], [700, 500, 1]);
  const other = tilesAnswer(resultOf(await shell.api.invoke("shell.tileMeta", { folder, stem: "s2" }), "shell.tileMeta"));
  assert.equal(other.tiles, "none");

  // Every tile the viewer asks for at each level, by the count of tiles it works out for it.
  const { pyramid } = answer;
  const { maxLevel, width, height, tileSize } = sourceShape(pyramid);
  const knows = (asked: string): boolean => shell.bridge.knowsFolder(asked);
  let served = 0;
  for (let libraryLevel = 0; libraryLevel <= maxLevel; libraryLevel++) {
    const scale = 1 / 2 ** (maxLevel - libraryLevel);
    for (let row = 0; row < Math.ceil((height * scale) / tileSize); row++) {
      for (let col = 0; col < Math.ceil((width * scale) / tileSize); col++) {
        const tile = tileOfLibrary(pyramid, libraryLevel, col, row);
        assert.ok(tile !== null);
        const named = parseTileUrl(`belljar://app/${tileUrl(tilesBase(folder, "s1"), tileKey(0, tile), 1)}`);
        assert.ok(named !== null);
        const file = await tileFile(named, knows);
        assert.ok(file !== null, tileKey(0, tile));
        const png = await readFile(file);
        assert.deepEqual({ width: png.readUInt32BE(16), height: png.readUInt32BE(20) }, tileSizeOf(pyramid, tile));
        served += 1;
      }
    }
  }
  assert.equal(served, pyramid.levels.length + 1, "two tiles at the full size and one at every level above it");
  assert.equal(await tileFile({ folder, stem: "s1", file: ["0", "0", "9_0.png"] }, knows), null);
});

test("the server tells which tiles are to be built again, and builds those alone", async () => {
  const stem = "s2";
  const raw = join(made.images, `${stem}.tif`);
  const projected = join(folder, "max", `${stem}.tif`);
  const build = async (): Promise<unknown> => resultOf(await shell.api.run("view.build_tiles", { folder, sections: [stem] }).done, "view.build_tiles");
  const built = { built: [stem], current: [], failed: [] };
  const current = { built: [], current: [stem], failed: [] };
  const told = async (): Promise<unknown> => {
    const answer = resultOf(await shell.api.invoke("view.tiles_status", { folder, sections: [stem] }), "view.tiles_status");
    return isRecord(answer) && Array.isArray(answer["sections"]) && isRecord(answer["sections"][0]) ? answer["sections"][0]["tiles"] : null;
  };
  assert.equal(await told(), "none");

  assert.deepEqual(await build(), built);
  assert.deepEqual([await told(), await build()], ["current", current]);

  await mkdir(join(folder, "max"), { recursive: true });
  await copyFile(raw, projected);
  assert.deepEqual([await told(), await build()], ["stale", built]);
  assert.deepEqual([await told(), await build()], ["current", current]);

  await utimes(projected, new Date(), new Date(Date.now() + 5_000));
  assert.deepEqual([await told(), await build()], ["stale", built]);

  await rm(projected);
  assert.deepEqual([await told(), await build(), await told()], ["stale", built, "current"]);
  const read = tilesAnswer(resultOf(await shell.api.invoke("shell.tileMeta", { folder, stem }), "shell.tileMeta"));
  assert.equal(read.tiles, "ready");
});

test("a build that fails tells the error of the server for the section, and one of no section of the project is refused", async () => {
  await writeFile(join(made.images, "s3.tif"), "not an image");

  const failed = resultOf(await shell.api.run("view.build_tiles", { folder, sections: ["s3"] }).done, "view.build_tiles");
  const unknown = await shell.api.run("view.build_tiles", { folder, sections: ["s1", "nothing"] }).done;

  assert.equal(typeof buildFailure(failed, "s3"), "string");
  assert.deepEqual(await shell.api.invoke("shell.tileMeta", { folder, stem: "s3" }), { ok: true, result: { tiles: "none" } });
  assert.deepEqual(failureOf(unknown), ["failed", -32602, "the project has no section 'nothing'"]);
});

test("a project is given another name, and listed by it in the folder it had", async () => {
  const renamed = await shell.api.invoke("project.rename", { folder, name: "  Left hemispheres " });
  const empty = await shell.api.invoke("project.rename", { folder, name: " " });

  assert.deepEqual(renamed, { ok: true, result: { folder, name: "Left hemispheres" } });
  assert.deepEqual(failureOf(empty), ["failed", -32602, "A project name has 1 to 100 characters"]);
  assert.equal(parseStatus(resultOf(await shell.api.invoke("project.status", { folder }), "project.status"))?.name, "Left hemispheres");
  const recent = parseRecent(resultOf(await shell.api.invoke("projects.recent"), "projects.recent"));
  assert.deepEqual(recent?.map((project) => [project.folder, project.name]), [[folder, "Left hemispheres"]]);
});

test("a project that is forgotten is listed no more", async () => {
  assert.deepEqual(await shell.api.invoke("projects.forget", { folder }), { ok: true, result: { forgotten: true } });

  assert.deepEqual(parseRecent(resultOf(await shell.api.invoke("projects.recent"), "projects.recent")), []);
});

test("a deleted project is moved to the trash whole when its folder holds nothing else, and its images stay", async () => {
  const images = await readdir(made.images);

  const deleted = await shell.api.invoke("shell.deleteProject", { folder });

  assert.deepEqual(deleted, { ok: true, result: { deleted: true, failed: [], kept: [] } });
  assert.deepEqual(await readdir(made.images), images);
  assert.deepEqual(await readdir(shell.trash), ["1-project"]);
  assert.equal((await readdir(shell.scratch)).includes("project"), false);
  assert.ok((await readdir(join(shell.trash, "1-project"))).includes("project.json"));
});

test("a project made in the folder of its images is deleted entry by entry, and listed no more", async () => {
  const inside = await shell.fixture({ stage: "images" });
  resultOf(await shell.api.run("project.create", { folder: inside.images, images: inside.images }).done, "project.create");
  const images = await readdir(inside.images).then((names) => names.filter((name) => name.endsWith(".tif")));

  const deleted = await shell.api.invoke("shell.deleteProject", { folder: inside.images });

  assert.deepEqual(deleted, { ok: true, result: { deleted: true, failed: [], kept: [] } });
  assert.ok(images.length > 0);
  assert.deepEqual(await readdir(inside.images), images);
  assert.deepEqual(parseRecent(resultOf(await shell.api.invoke("projects.recent"), "projects.recent")), []);
});
