// The steps of a project from the Project screen's model through the bridge to the stand-in server.
import assert from "node:assert/strict";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import type { Progress } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { acceptParams, parsePositions } from "../renderer/positions-model.mjs";
import { markOf, parseStatus, stripOf, type ProjectStatus } from "../renderer/projects-model.mjs";
import {
  STEP_METHODS,
  failedSections,
  failedText,
  lastRun,
  nextRow,
  positionsHash,
  queued,
  rowsOf,
  runAfter,
  runDetail,
  runError,
  runFraction,
  runText,
  type Running,
  type RunStep,
} from "../renderer/run-model.mjs";
import { isSuperseded } from "../renderer/section-model.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");
const FOLDER = "/data/cohort-a/pilot";

const started: RpcClient[] = [];

async function shell(env: Record<string, string> = {}): Promise<{ readonly bridge: Bridge; readonly client: RpcClient }> {
  const client = new RpcClient({
    command: process.execPath,
    args: [FAKE_SERVER],
    env: { ...process.env, FAKE_SERVER_PROJECTS: "some", ...env },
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
  return { bridge, client };
}

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

async function status(bridge: Bridge): Promise<ProjectStatus> {
  const outcome = await bridge("project.status", { folder: FOLDER });
  const read = outcome.ok ? parseStatus(outcome.result) : null;
  assert.ok(read !== null);
  return read;
}

function states(read: ProjectStatus, running: Running | null = null): string[] {
  return rowsOf(FOLDER, read, running).map((row) => `${row.key}:${row.state}`);
}

const NONE = new Set<RunStep>();

test("a new project has its first steps ready and the ones that read from others locked", async () => {
  const { bridge } = await shell();

  const read = await status(bridge);
  const rows = rowsOf(FOLDER, read, null);

  assert.deepEqual(states(read), [
    "max_projection:ready",
    "sharpen:optional",
    "estimate:ready",
    "positions:locked",
    "align:locked",
    "review:locked",
    "detect:ready",
    "count:locked",
    "collate:locked",
  ]);
  assert.equal(rows[0]?.count, "0 / 12");
  assert.deepEqual(rows[0]?.action, { kind: "run", step: "max_projection" });
  assert.equal(rows[3]?.action, null);
  assert.equal(nextRow(rows, NONE)?.key, "max_projection");
  assert.equal(nextRow(rows, new Set<RunStep>(["max_projection"]))?.key, "estimate", "sharpening is never the next step");
});

test("while a stack is not projected the steps that read its image are locked and max projection is next", async () => {
  const { bridge } = await shell();

  const rows = rowsOf(FOLDER, await status(bridge), null, null, ["detection"]);

  assert.deepEqual(
    rows.filter((row) => row.action?.kind !== "link" && row.images.length > 0).map((row) => `${row.key}:${row.state}`),
    ["max_projection:ready", "sharpen:locked", "estimate:ready", "positions:locked", "align:locked", "review:locked", "detect:locked"],
  );
  assert.equal(nextRow(rows, NONE)?.key, "max_projection");
});

test("with no stack in the project a max projection has no row, and nothing waits on it or on sharpening", async () => {
  const { bridge } = await shell({ FAKE_SERVER_STACKS: "0" });

  const read = await status(bridge);
  const rows = rowsOf(FOLDER, read, null);

  assert.deepEqual(states(read).slice(0, 2), ["sharpen:optional", "estimate:ready"]);
  assert.equal(nextRow(rows, NONE)?.key, "estimate");
  assert.equal(markOf(read).word, "READY");
  assert.deepEqual(stripOf(read).map((step) => step.label), ["Estimate", "Align", "Detect", "Count"]);
});

test("a review needs the user from the first section it has to show until every one is accepted", async () => {
  const { bridge } = await shell();
  await bridge(STEP_METHODS.estimate, { project: FOLDER });
  const before = await status(bridge);
  const row = (read: ProjectStatus): unknown[] => {
    const found = rowsOf(FOLDER, read, null).find((candidate) => candidate.key === "positions");
    return [found?.state, found?.mark.word, found?.count];
  };
  const got = await bridge("review.positions.get", { folder: FOLDER });
  const positions = got.ok ? parsePositions(got.result) : null;
  assert.ok(positions !== null);

  await bridge("review.positions.set", acceptParams(FOLDER, positions, positions, null));
  const after = await status(bridge);

  assert.deepEqual(row(before), ["needs", "NEEDS YOU", "0 / 12 accepted"]);
  assert.equal(nextRow(rowsOf(FOLDER, before, null), new Set<RunStep>(["max_projection", "estimate"]))?.key, "positions");
  assert.deepEqual(row(after), ["done", "DONE", "12 / 12 accepted"]);
  assert.equal(nextRow(rowsOf(FOLDER, after, null), new Set<RunStep>(["max_projection", "estimate"]))?.key, "align");
});

test("a step runs for every section, is told queued until the server takes it up, and is done after", async () => {
  const { bridge, client } = await shell();
  let running: Running = queued("estimate", 0);
  const told: string[] = [runText(running)];
  client.on("progress", (progress: Progress) => {
    running = runAfter(running, progress, 1_000);
    told.push(runText(running));
  });
  assert.ok(states(await status(bridge), running).includes("estimate:queued"));

  const outcome = await bridge(STEP_METHODS.estimate, { project: FOLDER });

  assert.ok(outcome.ok);
  assert.deepEqual([failedSections(outcome.result), runError(outcome.result)], [[], null]);
  assert.deepEqual(told.slice(0, 4), ["Estimate · Queued", "Estimating", "Estimating 1 / 12 · s1", "Estimating 2 / 12 · s2"]);
  assert.equal(runFraction(running), 1);
  const after = await status(bridge);
  const rows = rowsOf(FOLDER, after, null);
  assert.deepEqual(states(after).slice(2, 5), ["estimate:done", "positions:needs", "align:ready"]);
  assert.deepEqual(rows[3]?.action, { kind: "link", href: positionsHash(FOLDER) });
  assert.equal(rows[2]?.count, "12 / 12");
  assert.ok(rowsOf(FOLDER, after, running).every((row) => row.action === null));
});

test("the sections a run failed for are named with their reason, and running again does what remains", async () => {
  const { bridge, client } = await shell({ FAKE_SERVER_STEP_FAILS: "s2,s5" });

  const first = await bridge(STEP_METHODS.sharpen, { project: FOLDER });
  assert.ok(first.ok);
  const failed = failedSections(first.result);
  const after = await status(bridge);
  const reported: (string | null)[] = [];
  client.on("progress", (progress: Progress) => reported.push(progress.section));
  const again = await bridge(STEP_METHODS.sharpen, { project: FOLDER });

  assert.deepEqual(failed, [
    { section: "s2", error: "The image of the section is not there." },
    { section: "s5", error: "The image of the section is not there." },
  ]);
  assert.equal(failedText(failed.length), "2 sections failed");
  const row = rowsOf(FOLDER, after, null)[1];
  assert.deepEqual([row?.state, row?.count, row?.action], ["failed", "2 failed", { kind: "run", step: "sharpen" }]);
  assert.equal(nextRow(rowsOf(FOLDER, after, null), NONE)?.key, "max_projection");
  assert.ok(again.ok);
  assert.deepEqual(reported, [null], "nothing but the failed sections remained, and those do not start");
  assert.equal(failedSections(again.result).length, 2);
});

test("a step the window cancels is answered as set aside and keeps the sections it finished", async () => {
  const { bridge, client } = await shell({ FAKE_SERVER_STEP_MS: "40" });
  const second = new Promise<void>((resolve) => {
    client.on("progress", (progress: Progress) => {
      if (progress.section === "s2") {
        resolve();
      }
    });
  });

  const running = bridge(STEP_METHODS.max_projection, { project: FOLDER });
  await second;
  assert.deepEqual(await bridge("shell.cancel", { method: STEP_METHODS.max_projection }), { ok: true, result: { cancelled: 1 } });
  const outcome = await running;

  assert.equal(isSuperseded(outcome), true);
  const again = await bridge(STEP_METHODS.max_projection, { project: FOLDER });
  assert.ok(again.ok);
  assert.equal(failedSections(again.result).length, 0);
  assert.equal(rowsOf(FOLDER, await status(bridge), null)[0]?.state, "done");
});

test("a step is run only in a project the window was shown, with the params the screen sends", async () => {
  const { bridge } = await shell();
  const refused = async (params: Record<string, unknown>): Promise<string | null> => {
    const outcome = await bridge("pipeline.align", params);
    return outcome.ok ? null : `${outcome.error.kind}: ${outcome.error.message}`;
  };

  assert.equal(await refused({ project: "/etc" }), "unknown-folder: folder is not one chosen in this window or listed to it");
  assert.equal(await refused({ project: "relative" }), "refused: project must be an absolute path");
  assert.equal(await refused({ project: FOLDER, model_path: "/m" }), "refused: model_path is not a param of this method");
  assert.equal(await refused({ project: FOLDER, input_dir: "/in" }), "refused: input_dir is not a param of this method");
  assert.equal(await refused({ project: FOLDER, sections: ["../s1"] }), "refused: sections must be a list of the names of sections");
  assert.equal(await refused({ project: FOLDER, force: "yes" }), "refused: force must be true or false");
  assert.equal(await refused({ project: FOLDER, sections: ["s1"], force: true }), null);
});

test("the stage of the section under way is told beside how long it has been worked on", () => {
  const frame = (current: number, section: string, message: string): Progress => ({
    id: 1,
    method: "pipeline.align",
    current,
    total: 17,
    message,
    section,
    etaSeconds: null,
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

test("a run that found every section done already says so on the row of its step", async () => {
  const { bridge } = await shell();
  await bridge(STEP_METHODS.estimate, { project: FOLDER });

  const again = await bridge(STEP_METHODS.estimate, { project: FOLDER });
  assert.ok(again.ok);
  const row = rowsOf(FOLDER, await status(bridge), null, lastRun("estimate", again.result)).find((found) => found.key === "estimate");

  assert.equal(row?.count, "12 / 12 · already done");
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
    "collate:absent",
  ]);
  assert.ok(rowsOf(FOLDER, before, null).every((row) => row.state !== "absent" || (row.action === null && row.count === "No detection images")));
  assert.equal(markOf(before).word, "IN PROGRESS");
  assert.equal(markOf(after).word, "DONE");
});
