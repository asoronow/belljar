import assert from "node:assert/strict";
import { test } from "node:test";

import type { InvokeOutcome } from "../api.mjs";
import { createBridge } from "../main/bridge.mjs";
import { RpcError } from "../main/rpc-client.mjs";
import { bridgeWithChosen, heldJob, invoke, invokeChosen, targets, type HeldJob } from "./bridge-targets.mjs";

const CREATE = { folder: "/data/brain", images: "/data/raw" };
const UNKNOWN = {
  ok: false,
  error: { kind: "refused", code: -32602, message: "A folder is not one chosen in this window or listed to it" },
} as const;

/** The requests that reached the server, without the listing the bridge asks for by itself. */
function reached(calls: readonly (readonly [string, unknown])[]): (readonly [string, unknown])[] {
  return calls.filter(([method]) => method !== "projects.recent");
}

test("a request is passed on as given once its folders are known, and checked by the server", async () => {
  const server = targets();
  const params = { ...CREATE, detection_images: "/data/cells", settings: { pixel_size_um: -1, strange: true } };

  assert.equal((await invokeChosen(server, "project.create", params)).ok, true);

  assert.deepEqual(reached(server.calls), [["project.create", params]]);
});

test("a refusal of the server is passed on in its own words", async () => {
  const server = targets(() => Promise.reject(new RpcError(-32602, "/data/brain already holds a project", undefined)));

  assert.deepEqual(await invokeChosen(server, "project.create", CREATE), {
    ok: false,
    error: { kind: "failed", code: -32602, message: "/data/brain already holds a project" },
  });
});

for (const purpose of ["images", "project", "legacy", "model"]) {
  test(`choosing for ${purpose} opens a dialog here and answers with what was chosen`, async () => {
    const server = targets();
    server.chosen = "/Volumes/Scope/brain6";

    assert.deepEqual(await invoke(server, "shell.chooseFolder", { purpose }), { ok: true, result: "/Volumes/Scope/brain6" });
    assert.deepEqual(server.dialogs, [purpose]);
    assert.deepEqual(server.calls, []);
  });
}

test("a dialog that was dismissed, or answered with a folder that is not absolute, answers with null", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "shell.chooseFolder", { purpose: "images" }), { ok: true, result: null });
  server.chosen = "relative/folder";
  assert.deepEqual(await invoke(server, "shell.chooseFolder", { purpose: "images" }), { ok: true, result: null });
});

test("a dialog is opened only for a purpose the window may name", async () => {
  const server = targets();

  const outcome = await invoke(server, "shell.chooseFolder", { purpose: "file" });

  assert.equal(outcome.ok ? null : outcome.error.code, -32602);
  assert.deepEqual(server.dialogs, []);
});

test("every folder a request names must be known: the project, its images and the sources of an older version", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, [CREATE.folder]);

  assert.deepEqual(await bridge("project.create", CREATE), UNKNOWN);
  assert.deepEqual(await bridge("project.create", { folder: "/etc", images: CREATE.folder }), UNKNOWN);
  assert.deepEqual(await bridge("project.import_legacy", { folder: CREATE.folder, sources: { images: CREATE.folder, max: "/etc" } }), UNKNOWN);
  assert.deepEqual(await bridge("project.set_detection_images", { folder: CREATE.folder, detection_images: "/etc" }), UNKNOWN);
  assert.deepEqual(await bridge("review.alignment.get", { project: "/Users/someone/.ssh" }), UNKNOWN);
  assert.equal((await bridge("project.set_detection_images", { folder: CREATE.folder, detection_images: null })).ok, true);
  assert.deepEqual(reached(server.calls), [["project.set_detection_images", { folder: CREATE.folder, detection_images: null }]]);
});

test("a step is run only in a project", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, [CREATE.folder]);

  assert.equal((await bridge("pipeline.align", { input_dir: CREATE.folder })).ok, false);
  assert.equal((await bridge("pipeline.align", { project: CREATE.folder })).ok, true);
  assert.deepEqual(reached(server.calls), [["pipeline.align", { project: CREATE.folder }]]);
});

test("a folder the window was not shown is looked for among the listed projects before it is refused", async () => {
  const server = targets((asked) => Promise.resolve(asked === "projects.recent" ? { projects: [{ folder: "/data/listed", name: "Listed" }, "noise"] } : "answered"));

  assert.deepEqual(await invoke(server, "project.open", { folder: "/data/listed" }), { ok: true, result: "answered" });
  assert.deepEqual(await invoke(server, "project.open", { folder: "/Users/someone/.ssh" }), UNKNOWN);
});

test("the folder a creation answers with can be opened, however the server spells it", async () => {
  const server = targets((asked) => Promise.resolve(asked === "project.create" ? { folder: "/private/data/brain", name: "brain" } : "answered"));
  const bridge = await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  const before = await bridge("project.open", { folder: "/private/data/brain" });
  await bridge("project.create", CREATE);
  const after = await bridge("project.open", { folder: "/private/data/brain" });

  assert.equal(before.ok, false);
  assert.equal(after.ok, true);
  assert.equal(bridge.knowsFolder("/private/data/brain"), true);
});

test("a deletion trashes only what the server lists inside the project, and keeps the project file while anything else stays", async () => {
  const own = ["tiles", "max", "project.json"].map((name) => `${CREATE.folder}/${name}`);
  let listed: readonly string[] = [...own, "/data/raw"];
  const server = targets((asked) => Promise.resolve(asked === "project.own_entries" ? { folder: CREATE.folder, entries: listed, kept: [`${CREATE.folder}/logs`] } : "answered"));
  const bridge = await bridgeWithChosen(server, [CREATE.folder]);
  const remove = (folder: string): Promise<InvokeOutcome> => bridge("shell.deleteProject", { folder });

  const strange = await remove("/data/raw");
  const outside = await remove(CREATE.folder);
  listed = own;
  server.untrashable.add(`${CREATE.folder}/max`);
  const partly = await remove(CREATE.folder);
  const kept = [...server.trashed];
  server.untrashable.clear();
  const whole = await remove(CREATE.folder);

  assert.deepEqual(strange, UNKNOWN);
  assert.deepEqual(outside, { ok: false, error: { kind: "refused", code: null, message: "The files of the project could not be listed" } });
  assert.deepEqual(partly, { ok: true, result: { deleted: false, failed: ["max"], kept: ["logs"] } });
  assert.deepEqual(kept, [`${CREATE.folder}/tiles`]);
  assert.deepEqual(whole, { ok: true, result: { deleted: true, failed: [], kept: ["logs"] } });
  assert.deepEqual(server.trashed.slice(1), own);
  assert.deepEqual(reached(server.calls).map(([method]) => method).slice(-2), ["project.own_entries", "projects.forget"]);
});

test("a project is not deleted while a step runs in it, and the building of its tiles is stopped first", async () => {
  const jobs = new Map<string, HeldJob>();
  const server = targets((asked) => {
    if (asked === "project.own_entries") {
      return Promise.resolve({ folder: CREATE.folder, entries: [CREATE.folder], kept: [] });
    }
    const job = heldJob();
    jobs.set(asked, job);
    return asked.startsWith("pipeline.") || asked === "view.build_tiles" ? job.result : Promise.resolve("answered");
  });
  const bridge = createBridge(server);
  server.chosen = CREATE.folder;
  await bridge("shell.chooseFolder", { purpose: "project" });
  server.cancel = (id) => {
    server.cancelled.push(id);
    jobs.get("view.build_tiles")?.fail(new RpcError(-32800, "cancelled", undefined));
    return Promise.resolve({ cancelled: true });
  };

  const step = bridge.run("step", "pipeline.align", { project: CREATE.folder });
  await new Promise((resolve) => setImmediate(resolve));
  const during = await bridge("shell.deleteProject", { folder: CREATE.folder });
  jobs.get("pipeline.align")?.finish({});
  await step;
  const tiles = bridge.run("tiles", "view.build_tiles", { folder: CREATE.folder });
  await new Promise((resolve) => setImmediate(resolve));
  const after = await bridge("shell.deleteProject", { folder: CREATE.folder });

  assert.deepEqual(during, { ok: false, error: { kind: "refused", code: null, message: "A run of this project is in progress" } });
  assert.equal((await tiles).ok, false);
  assert.equal(server.cancelled.length, 1);
  assert.deepEqual(after, { ok: true, result: { deleted: true, failed: [], kept: [] } });
  assert.deepEqual(server.trashed, [CREATE.folder]);
});

test("a folder chosen in one window's bridge is not known to another", async () => {
  const server = targets();
  await bridgeWithChosen(server, [CREATE.folder, CREATE.images]);

  assert.equal((await invoke(server, "project.create", CREATE)).ok, false);
});

test("the meta of the tiles of a section is read for a project the window knows, and for no other", async () => {
  const server = targets();
  server.meta = { tiles: "unreadable" };
  const bridge = await bridgeWithChosen(server, [CREATE.folder]);

  assert.deepEqual(await bridge("shell.tileMeta", { folder: CREATE.folder, stem: "s1", detection: true }), { ok: true, result: { tiles: "unreadable" } });
  assert.equal((await bridge("shell.tileMeta", { folder: "/etc", stem: "s1" })).ok, false);
  assert.equal((await bridge("shell.tileMeta", { folder: CREATE.folder, stem: "../s1" })).ok, false);
  assert.deepEqual(server.metas, [[CREATE.folder, "s1", "detection"]]);
});
