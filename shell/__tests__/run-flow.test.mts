// The steps of a project from the Project screen's model through the bridge to the stand-in server.
import assert from "node:assert/strict";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import type { Progress } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { parseStatus, type ProjectStatus } from "../renderer/projects-model.mjs";
import {
  STEP_METHODS,
  failedSections,
  failedText,
  nextStep,
  positionsHash,
  rowsOf,
  runAfter,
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
    "sharpen:ready",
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
  assert.equal(nextStep(rows, NONE), "max_projection");
  assert.equal(nextStep(rows, new Set<RunStep>(["max_projection", "sharpen"])), "estimate");
});

test("a step runs for every section, is told queued until the server takes it up, and is done after", async () => {
  const { bridge, client } = await shell();
  let running: Running = { step: "estimate", started: false, current: 0, total: 0, section: null };
  const told: string[] = [runText(running)];
  client.on("progress", (progress: Progress) => {
    running = runAfter(running, progress);
    told.push(runText(running));
  });
  assert.ok(states(await status(bridge), running).includes("estimate:queued"));

  const outcome = await bridge(STEP_METHODS.estimate, { project: FOLDER });

  assert.ok(outcome.ok);
  assert.deepEqual([failedSections(outcome.result), runError(outcome.result)], [[], null]);
  assert.deepEqual(told.slice(0, 4), ["Estimate · Queued", "Estimate", "Estimate · s1", "Estimate · s2"]);
  assert.equal(runFraction(running), 1);
  const after = await status(bridge);
  const rows = rowsOf(FOLDER, after, null);
  assert.deepEqual(states(after).slice(2, 5), ["estimate:done", "positions:ready", "align:ready"]);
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
  assert.equal(nextStep(rowsOf(FOLDER, after, null), NONE), "max_projection");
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

test("a run that could do nothing tells the sentence of the server", () => {
  const result = { success: false, errors: ["The atlas for adult brains is not ready on this machine."], sections: [] };

  assert.equal(runError(result), "The atlas for adult brains is not ready on this machine.");
  assert.equal(runError({ success: true, errors: [] }), null);
  assert.deepEqual(failedSections({ sections: [{ section: "s1", outcome: "failed", reason: "failed", error: null }, "x"] }), [
    { section: "s1", error: "The step failed for this section" },
  ]);
});
