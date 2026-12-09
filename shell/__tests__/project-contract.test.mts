// The answers of the real server, as its own tests wrote them to the fixture, read by the
// parsers of the window. The Python test of the same fixture fails when the server answers
// otherwise, so a change on that side arrives here.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { isRecord } from "../api.mjs";
import { parseRecent, parseSettings, parseStatus, projectMeta, rowOf, stripOf } from "../renderer/projects-model.mjs";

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

test("the status of the server gives a row and a strip of the six steps", async () => {
  const read = await answers();
  const status = parseStatus(read["project.status"]);
  const recent = parseRecent(read["projects.recent"]);
  assert.ok(status !== null && recent !== null);
  const [listed, gone] = recent;
  assert.ok(listed !== undefined && gone !== undefined);

  const row = rowOf(listed, status);

  assert.equal(row.name, "Brain 6");
  assert.equal(row.mark.word, "FAILED");
  assert.equal(row.meta, "3 sections");
  assert.deepEqual(row.track, ["done", "failed", "empty", "empty", "empty", "empty"]);
  assert.deepEqual(
    stripOf(status).map((step) => [step.label, step.count]),
    [
      ["Max projection", "3 / 3"],
      ["Sharpen", "1 / 3"],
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
    "3 sections · Adult · Pixel size not set · Both hemispheres · Automatic image type",
  );
});
