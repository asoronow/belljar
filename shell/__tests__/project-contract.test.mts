// The answers of the real server, as its own tests wrote them to the fixture, read by the
// parsers of the window. The Python test of the same fixture fails when the server answers
// otherwise, so a change on that side arrives here.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import { isRecord, type Progress } from "../api.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { creatingText, notImportedOf } from "../renderer/new-project-model.mjs";
import { parseRecent, parseSettings, parseStatus, projectMeta, rowOf, stripOf } from "../renderer/projects-model.mjs";
import { parseSections } from "../renderer/section-model.mjs";

const FIXTURE = join(import.meta.dirname, "..", "..", "shell", "__tests__", "fixtures", "project-contract.json");

async function answers(): Promise<Record<string, unknown>> {
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));
  return read;
}

test("the recent projects of the server are read, the missing one marked", async () => {
  const recent = parseRecent((await answers())["projects.recent"]);

  assert.deepEqual(recent, [
    { folder: "/fixture/brain", name: "Brain 6", missing: false },
    { folder: "/fixture/gone", name: "gone", missing: true },
  ]);
});

test("the status of the server gives a row and a strip of the steps a project is told by", async () => {
  const read = await answers();
  const status = parseStatus(read["project.status"]);
  const recent = parseRecent(read["projects.recent"]);
  assert.ok(status !== null && recent !== null);
  const [listed, gone] = recent;
  assert.ok(listed !== undefined && gone !== undefined);

  const row = rowOf(listed, status);

  assert.equal(row.name, "Brain 6");
  assert.equal(row.mark.word, "READY");
  assert.equal(row.meta, "3 sections");
  assert.deepEqual(row.track, ["empty", "empty", "empty", "empty"]);
  assert.deepEqual(
    stripOf(status).map((step) => [step.label, step.count]),
    [
      ["Estimate", "0 / 3"],
      ["Align", "0 / 3"],
      ["Detect", "0 / 3"],
      ["Count", "0 / 3"],
    ],
  );
  assert.equal(rowOf(gone, null).mark.word, "MISSING");
});

test("the project the server opens without its sections gives the meta line", async () => {
  const read = await answers();
  const opened = read["project.open"];
  const status = parseStatus(read["project.status"]);
  assert.ok(status !== null && isRecord(opened));

  assert.equal("sections" in opened, false);
  assert.equal(opened["folder"], "/fixture/brain");
  assert.equal(
    projectMeta(status, parseSettings(opened)),
    "3 sections · Adult · Pixel size not set · Whole sections · Automatic image type",
  );
});

test("the project the server creates lists its sections by the size of their images", async () => {
  const created = (await answers())["project.create"];

  assert.deepEqual(
    parseSections(created).map((section) => [section.stem, section.alignment, section.detection, section.state]),
    ["s1", "s2", "s3"].map((stem) => [stem, { name: `${stem}.png`, size: "8 × 6", notes: "", large: null, refused: null }, null, "empty"]),
  );
});

test("the pairing the server previews lists each section with both of its images", async () => {
  const previewed = (await answers())["project.preview"];

  assert.deepEqual(
    parseSections(previewed).map((section) => [section.stem, section.alignment.name, section.detection]),
    [
      ["s1", "s1.png", { name: "c1.tif", size: "64 × 48", notes: "2 planes", large: null, refused: null }],
      ["s2", "s2.png", { name: "c2.tif", size: "64 × 48", notes: "2 planes", large: null, refused: null }],
      ["s3", "s3.png", { name: "c3.tif", size: "64 × 48", notes: "2 planes", large: null, refused: null }],
    ],
  );
});

test("what the server did not bring in of an older version is read from its answer", async () => {
  const imported = (await answers())["project.import_legacy"];

  assert.equal(parseSections(imported)?.length, 3);
  assert.deepEqual(notImportedOf(imported), {
    lines: [
      "other.tif: No image of this name.",
      "s2, max projections: No file for this section.",
      "s3, max projections: No file for this section.",
    ],
    more: 0,
  });
});

test("the progress of a creation counts the images read, and ends at their count", async () => {
  const told = (await answers())["project.create progress"];
  assert.ok(Array.isArray(told));

  const [start, ...reports] = told;
  assert.ok(isRecord(start) && start["started"] === true && start["total"] === 0);
  assert.deepEqual(
    reports.map((frame: unknown) => (isRecord(frame) && typeof frame["current"] === "number" ? creatingText(frame["current"], 3) : null)),
    ["Reading image 1 of 3", "Reading image 2 of 3", "Reading image 3 of 3", "Reading image 3 of 3"],
  );
});

/** The keys of a value and of all it holds, with the kind of each of its ends. */
function shapeOf(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.slice(0, 1).map(shapeOf);
  }
  if (isRecord(value)) {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, shapeOf(value[key])]));
  }
  return value === null ? "null" : typeof value;
}

const started: RpcClient[] = [];

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

test("the stand-in server creates a project as the real one does, frame for frame", async () => {
  const read = await answers();
  const client = new RpcClient({ command: process.execPath, args: [join(import.meta.dirname, "fake-server.mjs")], env: process.env });
  started.push(client);
  const progress: Progress[] = [];
  client.on("progress", (told) => progress.push(told));
  client.start();

  const created = await client.call("project.create", { folder: "/fixture/made", images: "/fixture/raw" });

  assert.deepEqual(shapeOf(created), shapeOf(read["project.create"]));
  const real = read["project.create progress"];
  assert.ok(Array.isArray(real));
  assert.deepEqual(
    progress.map((told) => [told.current, told.total, told.section, told.etaSeconds === null]),
    real.map((told: unknown) => (isRecord(told) ? [told["current"], told["total"], told["section"], told["eta_seconds"] === null] : null)),
  );
});

test("the stand-in server runs a step in a project as the real one does, frame for frame", async () => {
  const read = await answers();
  const env = { ...process.env, FAKE_SERVER_STEP_FAILS: "s2" };
  const client = new RpcClient({ command: process.execPath, args: [join(import.meta.dirname, "fake-server.mjs")], env });
  started.push(client);
  client.start();
  await client.call("project.create", { folder: "/fixture/stacks", images: "/fixture/stacks-raw" });
  const progress: Progress[] = [];
  client.on("progress", (told) => progress.push(told));

  const ran = await client.call("pipeline.max_projection", { project: "/fixture/stacks" });
  const again = await client.call("pipeline.max_projection", { project: "/fixture/stacks", sections: ["s1"] });

  const real = read["pipeline.max_projection in a project"];
  assert.deepEqual(ran, real);
  const frames = read["pipeline.max_projection in a project progress"];
  assert.ok(Array.isArray(frames));
  assert.deepEqual(
    progress.slice(0, frames.length).map((told) => [told.current, told.total, told.section, told.etaSeconds === null]),
    frames.map((told: unknown) => (isRecord(told) ? [told["current"], told["total"], told["section"], told["eta_seconds"] === null] : null)),
  );
  assert.ok(isRecord(again) && Array.isArray(again["sections"]));
  assert.deepEqual(again["sections"], [{ section: "s1", outcome: "skipped", reason: null, error: null }]);
});
