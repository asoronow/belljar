import assert from "node:assert/strict";
import { test } from "node:test";

import { SERVER_METHODS, type EnvironmentStatus, type JobProgress } from "../api.mjs";
import { CALL_TIME_LIMIT_MS, QUICK_METHODS, createBridge } from "../main/bridge.mjs";
import { RpcError, RpcTimeoutError, ServerGoneError } from "../main/rpc-client.mjs";
import { bridgeWithChosen, invoke, targets } from "./bridge-targets.mjs";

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
      "project.rename",
      "project.own_entries",
      "project.create",
      "project.import_legacy",
      "view.build_tiles",
      "view.tiles_status",
      "view.atlas_slice",
      "view.region_at",
      "review.positions.get",
      "review.positions.set",
      "review.positions.repredict",
      "review.mask.get",
      "review.mask.set",
      "settings.get",
      "settings.set",
      "settings.reset",
      "pipeline.max_projection",
      "pipeline.sharpen",
      "pipeline.estimate",
      "pipeline.align",
      "pipeline.detect",
      "pipeline.count",
      "review.alignment.get",
      "review.alignment.set",
      "view.label_outlines",
      "view.label_at",
      "review.labels.get",
      "review.labels.set",
      "view.regions",
      "review.detections.get",
      "log.get",
      "log.follow",
      "log.unfollow",
    ],
  );
});

test("an allowed method is passed on without params and its result returned", async () => {
  const server = targets();

  assert.deepEqual(await invoke(server, "models.status", undefined), { ok: true, result: "answered" });
  assert.deepEqual(await invoke(server, "models.fetch", undefined), { ok: true, result: "answered" });
  assert.deepEqual(server.calls, [
    ["models.status", undefined],
    ["models.fetch", undefined],
  ]);
});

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
      error: { kind: "refused", code: -32601, message: "This method is not one the window may call" },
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

test("the environment is asked about and built here, its build stopped by its token, and it counts as ready where there is none", async () => {
  const asked: string[] = [];
  let built: (status: EnvironmentStatus) => void = () => undefined;
  const server = {
    ...targets(),
    environment: {
      status: () => {
        asked.push("status");
        return Promise.resolve({ state: "needed", problem: null } as const);
      },
      build: (onProgress: (progress: JobProgress) => void) => {
        asked.push("build");
        onProgress({ current: 500, total: 1000, message: "install", section: null, started: false });
        return new Promise<EnvironmentStatus>((resolve) => {
          built = resolve;
        });
      },
      stop: () => {
        asked.push("stop");
        built({ state: "needed", problem: null });
      },
    },
  };
  const bridge = createBridge(server);
  const without = createBridge(targets());

  assert.deepEqual(await bridge("shell.environment", undefined), { ok: true, result: { state: "needed", problem: null } });
  const building = bridge.run("build-1", "shell.buildEnvironment", undefined);
  await bridge.cancel("no-such-run");
  await bridge.cancel("build-1");
  assert.deepEqual(await building, { ok: true, result: { state: "needed", problem: null } });
  assert.deepEqual(asked, ["status", "build", "stop"]);
  assert.deepEqual(server.reports, [{ token: "build-1", current: 500, total: 1000, message: "install", section: null, started: false }]);
  assert.deepEqual(await without("shell.environment", undefined), { ok: true, result: { state: "ready", problem: null } });
  assert.deepEqual(await without.run("build-2", "shell.buildEnvironment", undefined), { ok: true, result: { state: "ready", problem: null } });
  assert.deepEqual(server.calls, []);
});

test("a run is not started through a call, nor a call through a run", async () => {
  const server = targets();
  const bridge = createBridge(server);

  assert.equal((await bridge("models.fetch", undefined)).ok, false);
  assert.equal((await bridge.run("run-1", "models.status", undefined)).ok, false);
  assert.equal((await bridge.run("", "models.fetch", undefined)).ok, false);
  assert.deepEqual(server.calls, []);
});

test("only a quick call is given a time limit: one that reads images, and a run, have none", async () => {
  const server = targets();
  const bridge = await bridgeWithChosen(server, ["/data/brain"]);

  await bridge("settings.get", undefined);
  await bridge("review.alignment.get", { project: "/data/brain" });
  await bridge("project.preview", { images: "/data/brain" });
  await bridge("models.fetch", undefined);

  assert.equal(server.limits.get("settings.get")?.timeoutMs, CALL_TIME_LIMIT_MS);
  assert.deepEqual(
    ["review.alignment.get", "project.preview", "models.fetch"].map((method) => server.limits.get(method)?.timeoutMs),
    [undefined, undefined, undefined],
  );
  assert.deepEqual(
    QUICK_METHODS.filter((method) => method.startsWith("project.") || method.startsWith("view.") || method.startsWith("review.")),
    [],
  );
});

const NOT_PLAIN_NAMES = ["../../etc/passwd", "a/b", "a\\b", "..", ".", ""];
const NAMING: readonly (readonly [string, (name: string) => readonly [string, Record<string, unknown>]])[] = [
  ["alone", (name) => ["view.label_outlines", { project: "/data/brain", section: name }]],
  ["as the stem of its tiles", (name) => ["shell.tileMeta", { folder: "/data/brain", stem: name }]],
  ["in a list", (name) => ["view.build_tiles", { folder: "/data/brain", sections: ["s1", name] }]],
  ["in a list of what is said of each", (name) => ["review.positions.set", { folder: "/data/brain", sections: [{ section: name, ap: 1 }] }]],
  ["as a key", (name) => ["review.alignment.set", { project: "/data/brain", sections: { [name]: "accepted" } }]],
];

for (const [where, request] of NAMING) {
  test(`a section named ${where} is refused unless its name is a plain one`, async () => {
    const server = targets();
    const bridge = await bridgeWithChosen(server, ["/data/brain"]);

    for (const name of NOT_PLAIN_NAMES) {
      const outcome = await bridge(...request(name));
      assert.deepEqual(outcome.ok ? null : [outcome.error.kind, outcome.error.code], ["refused", -32602], JSON.stringify(name));
    }
    assert.deepEqual(server.calls, []);
    assert.deepEqual(server.metas, []);
    assert.equal((await bridge(...request("s1"))).ok, true);
  });
}

test("a call that ran out of time comes back as unavailable", async () => {
  const server = targets(() => Promise.reject(new RpcTimeoutError("models.status", 30_000)));

  assert.deepEqual(await invoke(server, "models.status", undefined), {
    ok: false,
    error: { kind: "unavailable", code: null, message: "The server did not answer in time" },
  });
});
