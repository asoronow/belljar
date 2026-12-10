import assert from "node:assert/strict";
import { test } from "node:test";

import { createBridge } from "../main/bridge.mjs";
import { RpcError } from "../main/rpc-client.mjs";
import { bridgeWithChosen, heldJob, invoke, invokeChosen, targets } from "./bridge-targets.mjs";

const FOLDER = "/data/brain";
const SLICE = { ap: 5400, angle_x: 1.5, angle_y: -2 };

const UNKNOWN_FOLDER = "folder is not one chosen in this window or listed to it";

/** A folder the window does not know is refused under a kind of its own, which the window words itself. */
function refusal(message: string): unknown {
  return { ok: false, error: { kind: message === UNKNOWN_FOLDER ? "unknown-folder" : "refused", code: -32602, message } };
}

test("the tiles of a project the window knows are built, for all its sections or the ones named", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, [FOLDER]);

  assert.deepEqual(await bridge("view.build_tiles", { folder: FOLDER }), { ok: true, result: "answered" });
  assert.deepEqual(await bridge("view.build_tiles", { folder: FOLDER, sections: ["s1", "s 02"] }), { ok: true, result: "answered" });
  assert.deepEqual(server.calls, [
    ["view.build_tiles", { folder: FOLDER }],
    ["view.build_tiles", { folder: FOLDER, sections: ["s1", "s 02"] }],
  ]);
  assert.deepEqual(server.limits.get("view.build_tiles"), {});
});

test("tiles are not built in a folder the window does not know", async () => {
  const server = targets();

  assert.deepEqual(
    await invoke(server, "view.build_tiles", { folder: "/etc" }),
    refusal(UNKNOWN_FOLDER),
  );
  assert.deepEqual(server.calls, []);
});

for (const [name, params, message] of [
  ["a relative folder", { folder: "brain" }, "folder must be an absolute path"],
  ["a param it does not take", { folder: FOLDER, force: true }, "force is not a param of this method"],
  ["sections that are no list", { folder: FOLDER, sections: "s1" }, "sections must be a list of the names of sections"],
  ["no section in the list", { folder: FOLDER, sections: [] }, "sections must be a list of the names of sections"],
  ["a section that leads elsewhere", { folder: FOLDER, sections: ["../x"] }, "sections must be a list of the names of sections"],
  ["a section that is no name", { folder: FOLDER, sections: [3] }, "sections must be a list of the names of sections"],
] as const) {
  test(`building tiles with ${name} is refused`, async () => {
    const server = targets();

    assert.deepEqual(await invokeChosen(server, "view.build_tiles", params), refusal(message));
    assert.deepEqual(server.calls, []);
  });
}

test("a build of tiles is a job the window can stop", async () => {
  const job = heldJob();
  const server = targets(() => job.result);
  const bridge = await bridgeWithChosen(server, [FOLDER]);

  const building = bridge("view.build_tiles", { folder: FOLDER, sections: ["s1"] });
  assert.deepEqual(await bridge("shell.cancel", { method: "view.build_tiles" }), { ok: true, result: { cancelled: 1 } });
  job.fail(new RpcError(-32800, "Cancelled", undefined));

  assert.deepEqual(await building, { ok: false, error: { kind: "failed", code: -32800, message: "Cancelled" } });
  assert.deepEqual(server.cancelled, [1]);
});

test("a cut of the atlas is asked for with the fields it takes and no other", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "view.atlas_slice", SLICE), { ok: true, result: "answered" });
  await invoke(server, "view.atlas_slice", { ...SLICE, hemisphere: "L", tilt_model: "linear", max_size: 2048 });
  await invoke(server, "view.region_at", { ...SLICE, x: 120.5, y: 0, hemisphere: "W" });

  assert.deepEqual(server.calls, [
    ["view.atlas_slice", SLICE],
    ["view.atlas_slice", { ...SLICE, hemisphere: "L", tilt_model: "linear", max_size: 2048 }],
    ["view.region_at", { ...SLICE, x: 120.5, y: 0, hemisphere: "W" }],
  ]);
  assert.deepEqual(server.limits.get("view.atlas_slice"), { timeoutMs: 120_000 });
  assert.deepEqual(server.limits.get("view.region_at"), { timeoutMs: 120_000 });
});

for (const [name, method, params, message] of [
  ["no position", "view.atlas_slice", { angle_x: 0, angle_y: 0 }, "ap must be a number"],
  ["an angle that is no number", "view.atlas_slice", { ...SLICE, angle_x: "1" }, "angle_x must be a number"],
  ["an angle that is not finite", "view.atlas_slice", { ...SLICE, angle_y: Number.NaN }, "angle_y must be a number"],
  ["a hemisphere it does not know", "view.atlas_slice", { ...SLICE, hemisphere: "X" }, "hemisphere must be one of W, L, R"],
  ["a tilt it does not know", "view.atlas_slice", { ...SLICE, tilt_model: "shear" }, "tilt_model must be one of rotation, linear"],
  ["a size too small", "view.atlas_slice", { ...SLICE, max_size: 15 }, "max_size must be a whole number from 16 to 8192"],
  ["a size too large", "view.atlas_slice", { ...SLICE, max_size: 8193 }, "max_size must be a whole number from 16 to 8192"],
  ["a size that is no whole number", "view.atlas_slice", { ...SLICE, max_size: 512.5 }, "max_size must be a whole number from 16 to 8192"],
  ["a point, which a cut does not take", "view.atlas_slice", { ...SLICE, x: 1, y: 1 }, "x is not a param of this method"],
  ["a file to read", "view.atlas_slice", { ...SLICE, path: "/etc/passwd" }, "path is not a param of this method"],
  ["no point", "view.region_at", SLICE, "x must be a number"],
  ["half a point", "view.region_at", { ...SLICE, x: 4 }, "y must be a number"],
  ["a point that is not finite", "view.region_at", { ...SLICE, x: 4, y: Number.POSITIVE_INFINITY }, "y must be a number"],
] as const) {
  test(`a query of the atlas with ${name} is refused`, async () => {
    const server = targets();

    assert.deepEqual(await invoke(server, method, params), refusal(message));
    assert.deepEqual(server.calls, []);
  });
}

test("a query that a newer one took the place of comes back with the code of a cancel", async () => {
  const server = targets(() => Promise.reject(new RpcError(-32800, "Superseded by a newer request", { trace: "x" })));

  assert.deepEqual(await invoke(server, "view.atlas_slice", SLICE), {
    ok: false,
    error: { kind: "failed", code: -32800, message: "Superseded by a newer request" },
  });
});

test("the meta of the tiles of a section is read for a project the window knows", async () => {
  const server = targets();
  server.meta = { tiles: "ready", meta: { version: 1, width: 10 } };
  const bridge = await bridgeWithChosen(server, [FOLDER]);

  assert.deepEqual(await bridge("shell.tileMeta", { folder: FOLDER, stem: "s1" }), { ok: true, result: { tiles: "ready", meta: { version: 1, width: 10 } } });
  server.meta = { tiles: "unreadable" };
  assert.deepEqual(await bridge("shell.tileMeta", { folder: FOLDER, stem: "s2" }), { ok: true, result: { tiles: "unreadable" } });
  await bridge("shell.tileMeta", { folder: FOLDER, stem: "s2", detection: true });
  assert.deepEqual(server.metas, [
    [FOLDER, "s1"],
    [FOLDER, "s2"],
    [FOLDER, "s2", "detection"],
  ]);
  assert.deepEqual(server.calls, [], "the server is not asked");
});

for (const [name, params, message] of [
  ["a folder the window does not know", { folder: "/etc", stem: "s1" }, UNKNOWN_FOLDER],
  ["no section", { folder: FOLDER }, "stem must be the name of a section"],
  ["a section that leads elsewhere", { folder: FOLDER, stem: "../../etc" }, "stem must be the name of a section"],
  ["a file of its own choosing", { folder: FOLDER, stem: "s1", file: "x" }, "file is not a param of this method"],
] as const) {
  test(`the meta of ${name} is refused`, async () => {
    const server = targets();
    const bridge = await bridgeWithChosen(server, [FOLDER]);

    assert.deepEqual(await bridge("shell.tileMeta", params), refusal(message));
    assert.deepEqual(server.metas, []);
  });
}

test("the folders the bridge knows are the ones chosen, listed or answered with", async () => {
  const answers: Record<string, unknown> = {
    "projects.recent": { projects: [{ folder: "/data/listed" }, { name: "no folder" }] },
    "project.open": { folder: "/data/kept-as" },
  };
  const server = targets((method) => Promise.resolve(answers[method] ?? "answered"));
  const bridge = createBridge(server);

  assert.equal(bridge.knowsFolder("/data/listed"), false);
  await bridge("projects.recent", undefined);
  server.chosen = "/data/chosen";
  await bridge("shell.chooseFolder", { purpose: "project" });
  await bridge("project.open", { folder: "/data/chosen" });

  for (const folder of ["/data/listed", "/data/chosen", "/data/kept-as"]) {
    assert.equal(bridge.knowsFolder(folder), true, folder);
  }
  for (const folder of ["/data", "/data/listed/tiles", "/data/other", ""]) {
    assert.equal(bridge.knowsFolder(folder), false, folder);
  }
});
