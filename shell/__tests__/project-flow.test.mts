// The project methods through the bridge and the client, against the stand-in server.
import assert from "node:assert/strict";
import { once } from "node:events";
import { join } from "node:path";
import { afterEach, test } from "node:test";

import type { Progress } from "../api.mjs";
import { createBridge, type Bridge } from "../main/bridge.mjs";
import { RpcClient } from "../main/rpc-client.mjs";
import { failureSentence } from "../renderer/failure.mjs";
import { notImportedOf } from "../renderer/new-project-model.mjs";
import { parseRecent, parseStatus, rowOf } from "../renderer/projects-model.mjs";

const FAKE_SERVER = join(import.meta.dirname, "fake-server.mjs");

const started: RpcClient[] = [];

/** A bridge on a server of its own, in which the user chose each of the folders in a dialog. */
async function shell(
  env: Record<string, string> = {},
  chosen: readonly string[] = ["/data/brain-7", "/data/raw"],
): Promise<{ readonly bridge: Bridge; readonly client: RpcClient }> {
  const answers = [...chosen];
  const client = new RpcClient({ command: process.execPath, args: [FAKE_SERVER], env: { ...process.env, ...env } });
  started.push(client);
  const bridge = createBridge({
    request: (method, params, options) => client.request(method, params, options),
    cancel: (id) => client.call("cancel", { id }, { timeoutMs: 5_000 }),
    restartServer: () => {
      client.start();
    },
    chooseFolder: () => Promise.resolve(answers.shift() ?? null),
    readTileMeta: () => Promise.resolve({ tiles: "none" as const }),
  });
  client.start();
  assert.equal((await bridge("ping", undefined)).ok, true);
  for (const _folder of chosen) {
    await bridge("shell.chooseFolder", { purpose: "project" });
  }
  return { bridge, client };
}

afterEach(async () => {
  for (const made of started.splice(0)) {
    made.killNow();
    await made.stop();
  }
});

async function listed(bridge: Bridge): Promise<string[]> {
  const outcome = await bridge("projects.recent", undefined);
  assert.equal(outcome.ok, true);
  return (parseRecent(outcome.ok ? outcome.result : null) ?? []).map((project) => project.folder);
}

test("no project is listed until one is created, which reports each image and heads the list", async () => {
  const { bridge, client } = await shell();
  const progress: Progress[] = [];
  client.on("progress", (told) => progress.push(told));

  assert.deepEqual(await listed(bridge), []);
  const created = await bridge("project.create", {
    folder: "/data/brain-7",
    images: "/data/raw",
    settings: { pixel_size_um: 0.65, age: "p7_10", image_type: "auto", hemispheres: "left" },
  });

  assert.equal(created.ok, true);
  assert.deepEqual(
    progress.map((told) => [told.method, told.current, told.total, told.section]),
    [
      ["project.create", 0, 0, null],
      ["project.create", 0, 3, "s1"],
      ["project.create", 1, 3, "s2"],
      ["project.create", 2, 3, "s3"],
      ["project.create", 3, 3, null],
    ],
  );
  assert.deepEqual(await listed(bridge), ["/data/brain-7"]);
});

test("an import makes the project, heads the list with it and says what was not brought in", async () => {
  const { bridge, client } = await shell({}, ["/data/brain-7", "/data/raw", "/data/old/strays"]);
  const progress: Progress[] = [];
  client.on("progress", (told) => progress.push(told));

  const imported = await bridge("project.import_legacy", {
    folder: "/data/brain-7",
    sources: { images: "/data/raw", alignment: "/data/old/strays" },
  });

  assert.equal(imported.ok, true);
  assert.deepEqual(notImportedOf(imported.ok ? imported.result : null), {
    lines: ["Annotation_other.pkl: No image of this name.", "s2, alignment: No file for this section."],
    more: 0,
  });
  assert.ok(progress.length > 0 && progress.every((told) => told.method === "project.import_legacy"));
  assert.deepEqual(await listed(bridge), ["/data/brain-7"]);
});

test("a creation that is cancelled answers with -32800 and lists no project", async () => {
  const { bridge, client } = await shell({ FAKE_SERVER_CREATE_STEP_MS: "50", FAKE_SERVER_CREATE_IMAGES: "200" });

  const creating = bridge("project.create", { folder: "/data/brain-7", images: "/data/raw" });
  await once(client, "progress");
  const cancelled = await bridge("shell.cancel", { method: "project.create" });
  const outcome = await creating;

  assert.deepEqual(cancelled, { ok: true, result: { cancelled: 1 } });
  assert.deepEqual(outcome, { ok: false, error: { kind: "failed", code: -32800, message: "Cancelled" } });
  assert.deepEqual(await listed(bridge), []);
});

test("what the server refuses of a creation comes back in its words", async () => {
  const { bridge } = await shell({ FAKE_SERVER_PROJECTS: "some" }, [
    "/data/cohort-b/brain-6",
    "/data/raw",
    "/data/new",
    "/data/empty",
  ]);

  const taken = await bridge("project.create", { folder: "/data/cohort-b/brain-6", images: "/data/raw" });
  const empty = await bridge("project.create", { folder: "/data/new", images: "/data/empty" });

  assert.deepEqual(taken, {
    ok: false,
    error: { kind: "failed", code: -32602, message: "/data/cohort-b/brain-6 already holds a project" },
  });
  assert.equal(empty.ok ? null : empty.error.message, "/data/empty holds no image that can be read");
});

test("the listed projects give a row each: in progress, done, failed, ready and missing", async () => {
  const { bridge } = await shell({ FAKE_SERVER_PROJECTS: "some" });
  const recent = await bridge("projects.recent", undefined);
  const projects = parseRecent(recent.ok ? recent.result : null) ?? [];

  const words: string[] = [];
  for (const project of projects) {
    const status = project.missing ? null : await bridge("project.status", { folder: project.folder });
    const standing = status === null ? "missing" : status.ok ? parseStatus(status.result) : "unreadable";
    words.push(rowOf(project, standing).mark.word);
  }

  assert.deepEqual(words, ["IN PROGRESS", "DONE", "FAILED", "READY", "MISSING"]);
});

test("opening a project moves it to the head of the list and forgetting one takes it off", async () => {
  const { bridge } = await shell({ FAKE_SERVER_PROJECTS: "some" });
  await listed(bridge);

  const opened = await bridge("project.open", { folder: "/data/cohort-a/pilot" });
  const forgotten = await bridge("projects.forget", { folder: "/Volumes/Scope/brain-2" });
  const folders = await listed(bridge);

  assert.equal(opened.ok, true);
  assert.deepEqual(forgotten, { ok: true, result: { forgotten: true } });
  assert.equal(folders[0], "/data/cohort-a/pilot");
  assert.equal(folders.includes("/Volumes/Scope/brain-2"), false);
});

test("a folder without a project is refused in the words of the server", async () => {
  const { bridge } = await shell({}, ["/data/nothing"]);

  const outcome = await bridge("project.open", { folder: "/data/nothing" });

  assert.deepEqual(outcome, {
    ok: false,
    error: { kind: "failed", code: -32602, message: "/data/nothing holds no project: there is no project.json" },
  });
});

test("an error inside the server reaches no screen in the words of its log", async () => {
  const broken = ["projects.recent", "project.open", "project.status", "projects.forget", "project.create"] as const;
  const { bridge } = await shell({ FAKE_SERVER_BROKEN: broken.join(",") });
  const params = { folder: "/data/brain-7", images: "/data/raw" };

  for (const method of broken) {
    const outcome = await bridge(method, method === "projects.recent" ? undefined : method === "project.create" ? params : { folder: params.folder });

    assert.deepEqual(outcome, { ok: false, error: { kind: "failed", code: -32603, message: "No module named 'brainglobe_atlasapi'" } }, method);
    assert.equal(outcome.ok || failureSentence(outcome.error, "The project could not be read"), "The project could not be read");
  }
});
