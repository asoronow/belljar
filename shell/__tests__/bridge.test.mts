import assert from "node:assert/strict";
import { test } from "node:test";

import { SERVER_METHODS, type Params } from "../api.mjs";
import { invoke, TIME_LIMITS_MS, type BridgeTargets } from "../main/bridge.mjs";
import { RpcError, RpcTimeoutError, ServerGoneError, type CallOptions } from "../main/rpc-client.mjs";

interface Recorded {
  readonly calls: [string, Params | undefined][];
  readonly limits: Map<string, CallOptions>;
  restarts: number;
}

function targets(answer: (method: string) => Promise<unknown> = () => Promise.resolve("answered")): BridgeTargets & Recorded {
  const recorded: BridgeTargets & Recorded = {
    calls: [],
    limits: new Map(),
    restarts: 0,
    call(method, params, options) {
      recorded.calls.push([method, params]);
      recorded.limits.set(method, options);
      return answer(method);
    },
    restartServer() {
      recorded.restarts += 1;
    },
  };
  return recorded;
}

test("the window reaches the status and fetch methods and no step of the pipeline", () => {
  assert.deepEqual(
    [...SERVER_METHODS],
    ["ping", "config.get", "models.status", "atlas.status", "system.status", "models.fetch", "atlas.fetch"],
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

for (const method of [...SERVER_METHODS, "shell.restartServer"]) {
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

for (const method of ["shutdown", "cancel", "config.set", "pipeline.align", "constructor", "", 7, null, ["ping"]]) {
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

test("the control methods are given a time limit and the fetches, which are jobs, none", async () => {
  const server = targets();

  for (const method of SERVER_METHODS) {
    await invoke(server, method, undefined);
  }

  assert.deepEqual(Object.fromEntries(server.limits), {
    ping: { timeoutMs: 30_000 },
    "config.get": { timeoutMs: 30_000 },
    "models.status": { timeoutMs: 30_000 },
    "atlas.status": { timeoutMs: 30_000 },
    "system.status": { timeoutMs: 120_000 },
    "models.fetch": {},
    "atlas.fetch": {},
  });
  assert.deepEqual(Object.keys(TIME_LIMITS_MS).filter((method) => method.endsWith(".fetch")), []);
});

test("a call that ran out of time comes back as unavailable", async () => {
  const server = targets(() => Promise.reject(new RpcTimeoutError("models.status", 30_000)));

  assert.deepEqual(await invoke(server, "models.status", undefined), {
    ok: false,
    error: { kind: "unavailable", code: null, message: "The server did not answer in time" },
  });
});
