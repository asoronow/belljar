import assert from "node:assert/strict";
import { test } from "node:test";

import { CHANNELS, type JobProgress } from "../api.mjs";
import { createBridge } from "../main/bridge.mjs";
import type { CallOptions } from "../main/rpc-client.mjs";
import { heldJob, targets, type HeldJob } from "./bridge-targets.mjs";
import { loadPreload } from "./preload-harness.mjs";

async function settled(): Promise<void> {
  await new Promise((resolve) => setImmediate(resolve));
}

test("each run is told its own progress and stopped by its own handle, through the preload and the bridge", async () => {
  const { electron, api } = loadPreload();
  const jobs: HeldJob[] = [];
  const sent: CallOptions[] = [];
  const server = targets();
  // The recorded server holds each job until the test ends it, and keeps the options of each request.
  server.request = (method, params, options) => {
    server.calls.push([method, params]);
    const job = heldJob();
    jobs.push(job);
    sent.push(options);
    return { id: jobs.length, result: job.result };
  };
  server.report = (frame) => {
    electron.push(CHANNELS.progress, frame);
  };
  const bridge = createBridge(server);
  electron.main = (channel, [first, second, third]) => {
    if (channel === CHANNELS.run) {
      return bridge.run(first, second, third);
    }
    return channel === CHANNELS.cancel ? bridge.cancel(first) : bridge(first, second);
  };

  const models = api.run("models.fetch");
  const atlas = api.run("atlas.fetch", { age_range: "p4_6" });
  const toModels: JobProgress[] = [];
  const toAtlas: JobProgress[] = [];
  models.onProgress((told) => toModels.push(told));
  atlas.onProgress((told) => toAtlas.push(told));
  await settled();
  const report = (current: number): JobProgress => ({ current, total: 9, message: "", section: null, started: false });
  sent[0]?.onProgress?.(report(1));
  sent[1]?.onProgress?.(report(5));
  sent[0]?.onProgress?.(report(2));

  assert.notEqual(models.id, atlas.id);
  assert.deepEqual(toModels, [report(1), report(2)]);
  assert.deepEqual(toAtlas, [report(5)]);

  atlas.cancel();
  await settled();
  assert.deepEqual(server.cancelled, [2]);

  jobs[1]?.fail(new Error("gone"));
  jobs[0]?.finish({ success: true });
  assert.deepEqual(await models.done, { ok: true, result: { success: true } });
  assert.equal((await atlas.done).ok, false);
  sent[0]?.onProgress?.(report(3));
  assert.equal(toModels.length, 2, "a run that ended is told nothing more");
});
