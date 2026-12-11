// The review of an alignment from its model through the bridge to the stand-in server.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import { isRecord } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import {
  acceptAll,
  alignmentHash,
  folderOfAlignmentHash,
  fitWithin,
  labelPixel,
  nextToReview,
  opacityOf,
  parseOutlines,
  parseReview,
  regionText,
  reviewMark,
  reviewSummary,
  thumbnailTiles,
  type ReviewSection,
} from "../renderer/alignment-model.mjs";
import {
  closed,
  editText,
  isDirty,
  parseLabelEdits,
  parseRegions,
  regionNamed,
  saveParams,
  toLabels,
  type LabelEdit,
} from "../renderer/label-edits-model.mjs";
import { parseStatus } from "../renderer/projects-model.mjs";
import { rowsOf } from "../renderer/run-model.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const FIXTURE = join(import.meta.dirname, "fixtures", "project-contract.json");
/** A project of the stand-in with 41 sections, of which the first 28 are aligned. */
const FOLDER = "/data/cohort-b/brain-6";

const started: RpcClient[] = [];

async function shell(): Promise<Bridge> {
  const client = new RpcClient({
    command: process.execPath,
    args: [FAKE_SERVER],
    env: { ...process.env, FAKE_SERVER_PROJECTS: "some" },
  });
  started.push(client);
  const bridge = createBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => {
      client.start();
    },
    chooseFolder: () => Promise.resolve(null),
    readTileMeta: () => Promise.resolve({ tiles: "none" as const }),
  });
  client.start();
  assert.equal((await bridge("projects.recent", undefined)).ok, true);
  return bridge;
}

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

async function review(bridge: Bridge, sections?: Record<string, unknown>): Promise<readonly ReviewSection[]> {
  const outcome =
    sections === undefined
      ? await bridge("review.alignment.get", { project: FOLDER })
      : await bridge("review.alignment.set", { project: FOLDER, sections });
  const read = outcome.ok ? parseReview(outcome.result) : null;
  assert.ok(read !== null);
  return read;
}

function shapeOf(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.slice(0, 1).map(shapeOf);
  }
  if (isRecord(value)) {
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, shapeOf(value[key])]));
  }
  return value === null ? "null" : typeof value;
}

test("the review lists the sections with what was said of each, and the aligned ones can be accepted or flagged", async () => {
  const bridge = await shell();

  const before = await review(bridge);
  const after = await review(bridge, { s1: "accepted", s2: "flagged" });

  assert.equal(before.length, 41);
  assert.deepEqual(
    [before[0], before[27], before[28]].map((section) => (section === undefined ? null : reviewMark(section).word)),
    ["ALIGNED", "ALIGNED", "NOT ALIGNED"],
  );
  assert.equal(reviewSummary(before), "0 / 28 accepted");
  assert.deepEqual(
    after.slice(0, 3).map((section) => reviewMark(section).word),
    ["ACCEPTED", "FLAGGED", "ALIGNED"],
  );
  assert.equal(reviewSummary(after), "1 / 28 accepted · 1 flagged");
  assert.equal(nextToReview(before, null), "s1");
  assert.equal(nextToReview(after, "s1"), "s3");
  assert.deepEqual(await review(bridge), after);
});

test("accepting all accepts every aligned section nothing was said of and leaves a flagged one flagged", async () => {
  const bridge = await shell();
  const flagged = await review(bridge, { s2: "flagged" });

  const changes = acceptAll(flagged);
  const after = await review(bridge, { ...changes });

  assert.equal(Object.keys(changes).length, 27);
  assert.equal("s2" in changes || "s29" in changes, false);
  assert.equal(reviewSummary(after), "27 / 28 accepted · 1 flagged");
  assert.deepEqual(acceptAll(after), {});
  assert.equal(nextToReview(after, "s5"), "s5");
  const cleared = await review(bridge, { s2: null });
  assert.equal(cleared[1]?.review, null);
});

test("the outlines of a section and the region under the pointer are had through the bridge", async () => {
  const bridge = await shell();

  const drawn = await bridge("view.label_outlines", { project: FOLDER, section: "s1", max_size: 150 });
  const inside = await bridge("view.label_at", { project: FOLDER, section: "s1", x: 150, y: 10 });
  const outside = await bridge("view.label_at", { project: FOLDER, section: "s1", x: 0, y: 0 });

  assert.ok(drawn.ok && inside.ok && outside.ok);
  const outlines = parseOutlines(drawn.result);
  assert.ok(outlines !== null);
  assert.deepEqual([outlines.width, outlines.height, outlines.labels], [150, 110, { width: 300, height: 220 }]);
  assert.deepEqual(Buffer.from(outlines.png, "base64").subarray(1, 4).toString(), "PNG");
  assert.deepEqual(labelPixel({ x: 1500, y: 2199 }, { width: 3000, height: 2200 }, outlines.labels), { x: 150, y: 219 });
  assert.deepEqual([regionText(inside.result), regionText(outside.result)], ["Isocortex", ""]);
  assert.equal(regionText({ id: 5, acronym: "VISp", name: "Primary visual area" }), "VISp · Primary visual area");
  assert.deepEqual([opacityOf("70"), opacityOf("400"), opacityOf("x")], [0.7, 1, 1]);
});

test("the stand-in answers the review and the outlines in the shape the real server does", async () => {
  const bridge = await shell();
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));

  const got = await bridge("review.alignment.get", { project: FOLDER });
  const set = await bridge("review.alignment.set", { project: FOLDER, sections: { s1: "accepted" } });
  const drawn = await bridge("view.label_outlines", { project: FOLDER, section: "s1" });

  assert.ok(got.ok && set.ok && drawn.ok);
  assert.deepEqual(shapeOf(got.result), shapeOf(read["review.alignment.get"]));
  assert.deepEqual(shapeOf(set.result), shapeOf(read["review.alignment.set"]));
  assert.deepEqual(shapeOf(drawn.result), shapeOf(read["view.label_outlines"]));
  assert.ok(parseReview(read["review.alignment.set"]) !== null && parseOutlines(read["view.label_outlines"]) !== null);
});

test("an area drawn on a section is kept as an edit of its labels, in the shape the real server answers", async () => {
  const bridge = await shell();
  const read: unknown = JSON.parse(await readFile(FIXTURE, "utf8"));
  assert.ok(isRecord(read));
  const section = { project: FOLDER, section: "s1" };
  const listed = await bridge("view.regions", { project: FOLDER });
  const regions = listed.ok ? parseRegions(listed.result) : null;
  const before = await bridge("review.labels.get", section);
  const kept = before.ok ? parseLabelEdits(before.result) : null;
  assert.ok(regions !== null && kept !== null);
  const corners = [{ x: 0, y: 0 }, { x: 4000, y: 0 }, { x: 4000, y: 9000 }].map((corner) => toLabels(corner, { width: 4000, height: 4400 }, kept.size));

  assert.deepEqual(corners, [{ x: 0, y: 0 }, { x: 300, y: 0 }, { x: 300, y: 220 }]);
  assert.equal(regionNamed(regions, "th")?.id, 549);
  assert.equal(regionNamed(regions, "TH · Thalamus")?.id, 549);
  assert.equal(regionNamed(regions, "hippocampal formation")?.id, 1089);
  assert.equal(regionNamed(regions, "cortex"), null);
  assert.equal(closed("erase", corners.slice(0, 2), null, kept.verticesLimit), null);
  assert.equal(closed("repaint", corners, null, kept.verticesLimit), null);
  const edits: LabelEdit[] = [];
  for (const edit of [closed("erase", corners, null, kept.verticesLimit), closed("repaint", corners, regionNamed(regions, "TH"), kept.verticesLimit)]) {
    assert.ok(edit !== null);
    edits.push(edit);
  }
  assert.deepEqual(edits.map((edit) => editText(edit, regions)), ["Erase", "Repaint · TH"]);
  assert.equal(isDirty(kept.edits, edits), true);

  const saved = await bridge("review.labels.set", saveParams(FOLDER, "s1", edits));
  const again = await bridge("review.labels.get", section);

  assert.ok(saved.ok && again.ok);
  assert.deepEqual(parseLabelEdits(again.result)?.edits, edits);
  assert.equal(isDirty(parseLabelEdits(saved.result)?.edits ?? [], edits), false);
  assert.deepEqual(shapeOf(saved.result), shapeOf(read["review.labels.set"]));
  assert.ok(parseLabelEdits(read["review.labels.set"]) !== null);
});

test("an edit that is not an erased or a repainted polygon does not reach the server", async () => {
  const bridge = await shell();
  const triangle = [[0, 0], [10, 0], [10, 10]];
  const refused = async (edit: Record<string, unknown>): Promise<string | null> => {
    const outcome = await bridge("review.labels.set", { project: FOLDER, section: "s1", edits: [edit] });
    return outcome.ok ? null : outcome.error.kind;
  };

  assert.equal(await refused({ kind: "erase", polygon: triangle.slice(0, 2) }), "refused");
  assert.equal(await refused({ kind: "erase", polygon: triangle, region: 315 }), "refused");
  assert.equal(await refused({ kind: "repaint", polygon: triangle }), "refused");
  assert.equal(await refused({ kind: "repaint", polygon: [[0, 0], [10, "0"], [10, 10]], region: 315 }), "refused");
  assert.equal(await refused({ kind: "repaint", polygon: triangle, region: 315, note: "x" }), "refused");
  assert.equal(await refused({ kind: "repaint", polygon: triangle, region: 315 }), null);
});

test("a review is asked only of a project the window was shown, in params the bridge knows", async () => {
  const bridge = await shell();
  const refused = async (method: string, params: Record<string, unknown>): Promise<string | null> => {
    const outcome = await bridge(method, params);
    return outcome.ok ? null : `${outcome.error.kind}: ${outcome.error.message}`;
  };

  assert.equal(await refused("review.alignment.get", { project: "/etc" }), "unknown-folder: folder is not one chosen in this window or listed to it");
  assert.equal(await refused("review.alignment.set", { project: FOLDER, sections: { s1: "fine" } }), "refused: a section is accepted or flagged, or null");
  assert.equal(await refused("review.alignment.set", { project: FOLDER, sections: {} }), "refused: sections must name the sections and what is said of each");
  assert.equal(await refused("view.label_at", { project: FOLDER, section: "s1", x: 0.5, y: 1 }), "refused: x must be a whole number");
  assert.equal(await refused("view.label_outlines", { project: FOLDER, section: "../s1" }), "refused: section must be the name of a section");
  assert.equal(await refused("view.label_outlines", { project: FOLDER, section: "s1", max_size: 4 }), "refused: max_size must be a whole number from 16 to 8192");
});

test("the row of the review on the Project screen opens once a section is aligned", async () => {
  const bridge = await shell();
  const rows = async (folder: string): Promise<(string | null)[]> => {
    const outcome = await bridge("project.status", { folder });
    const status = outcome.ok ? parseStatus(outcome.result) : null;
    assert.ok(status !== null);
    const row = rowsOf(folder, status, null).find((candidate) => candidate.key === "review");
    return [row?.state ?? null, row?.action?.kind === "link" ? row.action.href : null];
  };

  assert.deepEqual(await rows(FOLDER), ["needs", alignmentHash(FOLDER)]);
  assert.deepEqual(await rows("/data/cohort-a/pilot"), ["locked", null]);
  assert.equal(folderOfAlignmentHash(alignmentHash(FOLDER)), FOLDER);
  assert.equal(folderOfAlignmentHash("#alignment/"), null);
});

test("a thumbnail is made of the one tile of each channel at the smallest level, fitted whole into its box", () => {
  const levels = [
    { width: 3000, height: 2200 },
    { width: 375, height: 275 },
  ];

  assert.deepEqual(thumbnailTiles({ channels: 2, levels }), ["0/1/0_0", "1/1/0_0"]);
  assert.deepEqual(thumbnailTiles({ channels: 2, levels: [] }), []);
  assert.deepEqual(fitWithin({ width: 375, height: 275 }, { width: 240, height: 160 }), { x: 11, y: 0, width: 218, height: 160 });
  assert.deepEqual(fitWithin({ width: 100, height: 400 }, { width: 240, height: 160 }), { x: 100, y: 0, width: 40, height: 160 });
});
