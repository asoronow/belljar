// The age ranges of the real `atlas.status`, as the server's own test wrote them to the
// fixture, read by the model of the window. The Python test of the same fixture fails when the
// server answers otherwise, so a change on that side arrives here.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { test } from "node:test";

import { AGE_RANGES } from "../renderer/ages.mjs";
import { INITIAL_ATLASES, atlasRows, atlasesAfter, parseAgeRanges } from "../renderer/atlases-model.mjs";

const FIXTURE = join(import.meta.dirname, "fixtures", "atlas-contract.json");

async function contract(): Promise<unknown> {
  return JSON.parse(await readFile(FIXTURE, "utf8"));
}

test("every age range the server tells of has a row, and every row an age range of the server", async () => {
  const onDisk = parseAgeRanges(await contract());

  assert.ok(onDisk !== null);
  assert.deepEqual(Object.keys(onDisk).sort(), [...AGE_RANGES].sort());
});

test("on a machine without any atlas every row is missing, and the young ones offer their download", async () => {
  const onDisk = parseAgeRanges(await contract());
  assert.ok(onDisk !== null);

  const rows = atlasRows(atlasesAfter(INITIAL_ATLASES, { type: "status", onDisk }), { serverReady: true, adult: "idle" });

  assert.deepEqual(rows.map((row) => row.mark.word), ["MISSING", "MISSING", "MISSING", "MISSING", "MISSING", "MISSING"]);
  assert.deepEqual(rows.map((row) => row.action?.kind ?? null), [null, "download", "download", "download", "download", "download"]);
});
