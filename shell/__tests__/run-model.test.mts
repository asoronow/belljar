import assert from "node:assert/strict";
import { test } from "node:test";

import type { JobProgress } from "../api.mjs";
import { markOf, parseStatus, type ProjectStatus } from "../renderer/projects-model.mjs";
import { failedSections, queued, rowsOf, runAfter, runDetail, runError, runText, type Running } from "../renderer/run-model.mjs";

const FOLDER = "/data/cohort-a/pilot";

function states(read: ProjectStatus, running: Running | null = null): string[] {
  return rowsOf(FOLDER, read, running).map((row) => `${row.key}:${row.state}`);
}

test("the stage of the section under way is told beside how long it has been worked on", () => {
  const frame = (current: number, section: string, message: string): JobProgress => ({
    current,
    total: 17,
    message,
    section,
    started: false,
  });
  const taken: Running = { ...queued("align", 0), started: true };

  const begun = runAfter(taken, frame(2, "R309_s003", "Registering R309_s003"), 10_000);
  const staged = runAfter(begun, frame(2, "R309_s003", "Refining"), 52_000);
  const next = runAfter(staged, frame(3, "R309_s004", "Registering R309_s004"), 58_000);

  assert.equal(runText(staged), "Aligning 3 / 17 · R309_s003");
  assert.equal(runText(staged, true), "Align · Cancelling", "a cancel that was asked for is told at once, whatever the step is at");
  assert.deepEqual([runDetail(begun, 13_000), runDetail(staged, 52_000)], ["0:03", "Refining · 0:42"]);
  assert.deepEqual([runText(next), runDetail(next, 58_000)], ["Aligning 4 / 17 · R309_s004", "0:00"]);
});

test("a run that could do nothing tells the sentence of the server", () => {
  const result = { success: false, errors: ["The atlas for adult brains is not ready on this machine."], sections: [] };

  assert.equal(runError(result), "The atlas for adult brains is not ready on this machine.");
  assert.equal(runError({ success: true, errors: [] }), null);
  assert.deepEqual(failedSections({ sections: [{ section: "s1", outcome: "failed", reason: "failed", error: null }, "x"] }), [
    { section: "s1", error: "The step failed for this section" },
  ]);
});

test("a project without detection images tells the steps that need them as not used, and is done once its alignment is reviewed", () => {
  const none = { pending: 0, done: 0, failed: 0 };
  const all = { pending: 0, done: 2, failed: 0 };
  const told = (verdicts: Record<string, string>): ProjectStatus => {
    const read = parseStatus({
      name: "Brain 8",
      section_count: 2,
      steps: { max_projection: none, sharpen: none, estimate: all, align: all, detect: none, count: none },
      reviews: { positions: { accepted: ["s1", "s2"], total: 2 }, alignment: { sections: verdicts, total: 2 } },
    });
    assert.ok(read !== null);
    return read;
  };
  const before = told({ s1: "accepted" });
  const after = told({ s1: "accepted", s2: "flagged" });

  assert.deepEqual(states(before), [
    "sharpen:absent",
    "estimate:done",
    "positions:done",
    "align:done",
    "review:needs",
    "detect:absent",
    "count:absent",
  ]);
  assert.ok(rowsOf(FOLDER, before, null).every((row) => row.state !== "absent" || (row.action === null && row.count === "No detection images")));
  assert.equal(markOf(before).word, "IN PROGRESS");
  assert.equal(markOf(after).word, "DONE");
});
