import assert from "node:assert/strict";
import { test } from "node:test";

import { JOB_METHODS, SERVER_METHODS, type Params } from "../api.mjs";
import { TIME_LIMITS_MS } from "../main/bridge.mjs";
import { RpcError, RpcTimeoutError, ServerGoneError } from "../main/rpc-client.mjs";
import { invoke, invokeChosen, targets } from "./bridge-targets.mjs";

const NO_PARAMS_METHODS = [
  "ping",
  "config.get",
  "models.status",
  "atlas.status",
  "system.status",
  "models.fetch",
  "projects.recent",
  "settings.get",
  "shell.restartServer",
];

test("the window reaches the status, fetch, project and viewer methods and the steps of the pipeline", () => {
  assert.deepEqual(
    [...SERVER_METHODS],
    [
      "ping",
      "config.get",
      "models.status",
      "atlas.status",
      "system.status",
      "models.fetch",
      "atlas.fetch",
      "projects.recent",
      "projects.forget",
      "project.open",
      "project.status",
      "project.preview",
      "project.preview_edit",
      "project.set_settings",
      "project.set_detection_images",
      "project.create",
      "project.import_legacy",
      "view.build_tiles",
      "view.tiles_status",
      "view.atlas_slice",
      "view.region_at",
      "review.positions.get",
      "review.positions.set",
      "settings.get",
      "settings.set",
      "settings.reset",
      "pipeline.max_projection",
      "pipeline.sharpen",
      "pipeline.estimate",
      "pipeline.align",
      "pipeline.detect",
      "pipeline.count",
      "pipeline.collate",
      "review.alignment.get",
      "review.alignment.set",
      "view.label_outlines",
      "view.label_at",
      "review.labels.get",
      "review.labels.set",
      "view.regions",
    ],
  );
});

test("an allowed method is passed on without params and its result returned", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "models.status", undefined), { ok: true, result: "answered" });
  assert.deepEqual(await invoke(server, "models.fetch", {}), { ok: true, result: "answered" });
  assert.deepEqual(server.calls, [
    ["models.status", undefined],
    ["models.fetch", undefined],
  ]);
});

for (const method of NO_PARAMS_METHODS) {
  test(`${method} takes no params: a request that names any is refused`, async () => {
    const server = targets();

    const outcome = await invoke(server, method, { models_dir: "/elsewhere" });

    assert.deepEqual(outcome, {
      ok: false,
      error: { kind: "refused", code: -32602, message: "This method takes no params" },
    });
    assert.deepEqual(server.calls, []);
    assert.equal(server.restarts, 0);
  });
}

for (const method of [
  "shutdown",
  "cancel",
  "config.set",
  "pipeline.validate",
  "project.set_order",
  "project.check",
  "constructor",
  "",
  7,
  null,
  ["ping"],
]) {
  test(`${JSON.stringify(method)} is refused without reaching the server`, async () => {
    const server = targets();

    const outcome = await invoke(server, method, {});

    assert.deepEqual(outcome, {
      ok: false,
      error: { kind: "refused", code: -32601, message: "This method is not open to the window" },
    });
    assert.deepEqual(server.calls, []);
    assert.equal(server.restarts, 0);
  });
}

for (const params of [["a"], "text", 3, null]) {
  test(`params ${JSON.stringify(params)} are refused: they are named or left out`, async () => {
    const server = targets();

    const outcome = await invoke(server, "ping", params);

    assert.equal(outcome.ok, false);
    assert.deepEqual(server.calls, []);
  });
}

test("an error of the server comes back as its code and message, without its data", async () => {
  const server = targets(() =>
    Promise.reject(new RpcError(-32603, "disk full", { type: "OSError", traceback: "File \"/internal/path.py\"" })),
  );

  assert.deepEqual(await invoke(server, "atlas.fetch", undefined), {
    ok: false,
    error: { kind: "failed", code: -32603, message: "disk full" },
  });
});

test("a call the server was not there for comes back as unavailable", async () => {
  const server = targets(() => Promise.reject(new ServerGoneError("The server ended (exit status 1)")));

  assert.deepEqual(await invoke(server, "ping", undefined), {
    ok: false,
    error: { kind: "unavailable", code: null, message: "The server is not running" },
  });
});

test("restarting the server is done here and not asked of the server", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "shell.restartServer", undefined), { ok: true, result: null });
  assert.equal(server.restarts, 1);
  assert.deepEqual(server.calls, []);
});

test("the environment is asked about, built and stopped here, and counts as ready where there is none to build", async () => {
  const asked: string[] = [];
  const server = {
    ...targets(),
    environment: {
      status: () => {
        asked.push("status");
        return Promise.resolve({ state: "needed", problem: null } as const);
      },
      build: () => {
        asked.push("build");
        return Promise.resolve({ state: "failed", problem: "download" } as const);
      },
      stop: () => {
        asked.push("stop");
      },
    },
  };
  const without = targets();

  assert.deepEqual(await invoke(server, "shell.environment", undefined), { ok: true, result: { state: "needed", problem: null } });
  assert.deepEqual(await invoke(server, "shell.buildEnvironment", undefined), { ok: true, result: { state: "failed", problem: "download" } });
  assert.deepEqual(await invoke(server, "shell.stopEnvironment", undefined), { ok: true, result: null });
  assert.deepEqual(asked, ["status", "build", "stop"]);
  assert.deepEqual(await invoke(without, "shell.environment", undefined), { ok: true, result: { state: "ready", problem: null } });
  assert.deepEqual(await invoke(without, "shell.buildEnvironment", undefined), { ok: true, result: { state: "ready", problem: null } });
  assert.equal((await invoke(server, "shell.buildEnvironment", { version: "2" })).ok, false);
  assert.deepEqual([...server.calls, ...without.calls], []);
});

test("the control methods are given a time limit and the jobs none", async () => {
  const server = targets();
  const params: Readonly<Record<string, Params>> = {
    "projects.forget": { folder: "/data/brain" },
    "project.open": { folder: "/data/brain" },
    "project.status": { folder: "/data/brain" },
    "project.preview": { images: "/data/raw" },
    "project.preview_edit": { folder: "/data/brain" },
    "project.set_settings": { folder: "/data/brain", settings: {} },
    "project.set_detection_images": { folder: "/data/brain", detection_images: null },
    "project.create": { folder: "/data/brain", images: "/data/raw" },
    "project.import_legacy": { folder: "/data/brain", sources: { images: "/data/raw", max: "/data/max" } },
    "view.build_tiles": { folder: "/data/brain" },
    "view.tiles_status": { folder: "/data/brain" },
    "view.atlas_slice": { ap: 5400, angle_x: 0, angle_y: 0 },
    "view.region_at": { ap: 5400, angle_x: 0, angle_y: 0, x: 1, y: 1 },
    "review.positions.get": { folder: "/data/brain" },
    "review.positions.set": { folder: "/data/brain", sections: [] },
    "settings.set": { values: { detection: { tile_size: 512 } } },
    "settings.reset": { keys: ["detection.tile_size"] },
    "review.alignment.get": { project: "/data/brain" },
    "review.alignment.set": { project: "/data/brain", sections: { s1: "accepted" } },
    "view.label_outlines": { project: "/data/brain", section: "s1" },
    "view.label_at": { project: "/data/brain", section: "s1", x: 1, y: 1 },
    "review.labels.get": { project: "/data/brain", section: "s1" },
    "review.labels.set": { project: "/data/brain", section: "s1", edits: [] },
    "view.regions": { project: "/data/brain" },
  };
  const inProject: Params = { project: "/data/brain" };

  for (const method of SERVER_METHODS) {
    const asked = method.startsWith("pipeline.") ? inProject : params[method];
    assert.equal((await invokeChosen(server, method, asked)).ok, true, method);
  }

  assert.deepEqual(Object.fromEntries(server.limits), {
    ping: { timeoutMs: 30_000 },
    "config.get": { timeoutMs: 30_000 },
    "models.status": { timeoutMs: 30_000 },
    "atlas.status": { timeoutMs: 30_000 },
    "system.status": { timeoutMs: 120_000 },
    "models.fetch": {},
    "atlas.fetch": {},
    "projects.recent": { timeoutMs: 30_000 },
    "projects.forget": { timeoutMs: 30_000 },
    "project.open": { timeoutMs: 30_000 },
    "project.status": { timeoutMs: 30_000 },
    "project.preview": { timeoutMs: 120_000 },
    "project.preview_edit": { timeoutMs: 120_000 },
    "project.set_settings": { timeoutMs: 30_000 },
    "project.set_detection_images": { timeoutMs: 120_000 },
    "project.create": {},
    "project.import_legacy": {},
    "view.build_tiles": {},
    "view.tiles_status": { timeoutMs: 30_000 },
    "view.atlas_slice": { timeoutMs: 120_000 },
    "view.region_at": { timeoutMs: 120_000 },
    "review.positions.get": { timeoutMs: 30_000 },
    "review.positions.set": { timeoutMs: 30_000 },
    "settings.get": { timeoutMs: 30_000 },
    "settings.set": { timeoutMs: 30_000 },
    "settings.reset": { timeoutMs: 30_000 },
    "pipeline.max_projection": {},
    "pipeline.sharpen": {},
    "pipeline.estimate": {},
    "pipeline.align": {},
    "pipeline.detect": {},
    "pipeline.count": {},
    "pipeline.collate": {},
    "review.alignment.get": { timeoutMs: 30_000 },
    "review.alignment.set": { timeoutMs: 30_000 },
    "view.label_outlines": { timeoutMs: 120_000 },
    "view.label_at": { timeoutMs: 120_000 },
    "review.labels.get": { timeoutMs: 120_000 },
    "review.labels.set": { timeoutMs: 120_000 },
    "view.regions": { timeoutMs: 120_000 },
  });
  assert.deepEqual(
    JOB_METHODS.filter((method) => method in TIME_LIMITS_MS),
    [],
  );
});

test("a call that ran out of time comes back as unavailable", async () => {
  const server = targets(() => Promise.reject(new RpcTimeoutError("models.status", 30_000)));

  assert.deepEqual(await invoke(server, "models.status", undefined), {
    ok: false,
    error: { kind: "unavailable", code: null, message: "The server did not answer in time" },
  });
});

test("an atlas is fetched for the settings or for one of the age ranges, and for nothing else", async () => {
  const server = targets();

  assert.equal((await invoke(server, "atlas.fetch", undefined)).ok, true);
  assert.equal((await invoke(server, "atlas.fetch", { age_range: "p4_6" })).ok, true);
  assert.deepEqual(server.calls, [
    ["atlas.fetch", undefined],
    ["atlas.fetch", { age_range: "p4_6" }],
  ]);
  for (const params of [{ age_range: "p1_3" }, { age_range: 4 }, { age_range: "p4_6", atlas_name: "another" }, { atlas_name: "another" }]) {
    const outcome = await invoke(server, "atlas.fetch", params);
    assert.equal(!outcome.ok && outcome.error.kind, "refused", JSON.stringify(params));
  }
  assert.equal(server.calls.length, 2);
});

test("the settings the window shows are changed by section and field, each in its own type", async () => {
  const server = targets();
  const values = { detection: { confidence_threshold: 0.9, tile_size: 512 }, align: { torch_threads: 2, fetch_weights: false } };

  assert.equal((await invoke(server, "settings.set", { values })).ok, true);
  assert.deepEqual(server.calls, [["settings.set", { values }]]);
});

for (const [name, params] of [
  ["no values", {}],
  ["values that are no object", { values: [["detection", {}]] }],
  ["no setting at all", { values: { detection: {} } }],
  ["a section the server keeps no settings of", { values: { training: { epochs: 1 } } }],
  ["the home directory", { values: { home_dir: "/elsewhere" } }],
  ["a section that is no object", { values: { detection: 5 } }],
  ["a setting of the server the window does not show", { values: { detection: { overlap_ratio: 0.2 } } }],
  ["another setting beside one the window shows", { values: { detection: { tile_size: 512, model_name: "another.pt" } } }],
  ["the atlas the server reads", { values: { atlas: { atlas_name: "another" } } }],
  ["a word where a number goes", { values: { detection: { tile_size: "512" } } }],
  ["a fraction where a whole number goes", { values: { align: { torch_threads: 2.5 } } }],
  ["a number where true or false goes", { values: { align: { fetch_weights: 1 } } }],
  ["true where a number goes", { values: { detection: { confidence_threshold: true } } }],
  ["nothing where a number goes", { values: { detection: { tile_size: null } } }],
  ["a value that is an object", { values: { detection: { tile_size: { $gt: 1 } } } }],
  ["a number that is not finite", { values: { detection: { tile_size: Number.NaN } } }],
  ["a field of no name the server could have", { values: { detection: { "__proto__.x": 1 } } }],
  ["another param beside the values", { values: { detection: { tile_size: 512 } }, path: "/elsewhere" }],
] as const) {
  test(`settings.set with ${name} is refused and does not reach the server`, async () => {
    const server = targets();

    const outcome = await invoke(server, "settings.set", params);

    assert.equal(!outcome.ok && outcome.error.kind, "refused");
    assert.equal(!outcome.ok && outcome.error.code, -32602);
    assert.deepEqual(server.calls, []);
  });
}

test("a fraction is taken where the setting is one, and a whole number too", async () => {
  const server = targets();

  assert.equal((await invoke(server, "settings.set", { values: { detection: { confidence_threshold: 1 } } })).ok, true);
  assert.equal((await invoke(server, "settings.set", { values: { detection: { confidence_threshold: 0.25 } } })).ok, true);
});

test("the settings the window shows are reset by their names, and nothing is reset all together", async () => {
  const server = targets();
  const keys = ["detection.tile_size", "align.torch_threads", "align.fetch_weights", "detection.confidence_threshold"];

  assert.equal((await invoke(server, "settings.reset", { keys })).ok, true);
  assert.deepEqual(server.calls, [["settings.reset", { keys }]]);
  for (const params of [
    undefined,
    {},
    { keys: [] },
    { keys: "detection.tile_size" },
    { keys: ["tile_size"] },
    { keys: ["detection"] },
    { keys: ["detection.overlap_ratio"] },
    { keys: ["training.epochs"] },
    { keys: ["detection.tile_size.more"] },
    { keys: ["detection.tile_size", "detection.tile_size"] },
    { keys: [7] },
    { all: true },
  ]) {
    const outcome = await invoke(server, "settings.reset", params);
    assert.equal(!outcome.ok && outcome.error.kind, "refused", JSON.stringify(params));
  }
  assert.equal(server.calls.length, 1);
});
